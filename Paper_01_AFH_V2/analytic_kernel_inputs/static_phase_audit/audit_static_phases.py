#!/usr/bin/env python3
"""Static all-phase B0/B1/B2/B3 audit, original 512 vs exact nominal DATA F.

No controller, ACK cost, replay, or source changes. All 38 original bank
maps and all 65,536 circular H=50 starts. Vectorized pinned CSA#2 core.
"""
from __future__ import annotations
from math import fsum
from pathlib import Path
import csv
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
INPUT=HERE.parent
sys.path.insert(0,str(INPUT/'correlation_investigation'))
from investigate_correlation import AA,PI,ONE,matrices,csa2_channels,horizon

N=65536;H=50;EPS=1e-4;PPM=1e6
CH=tuple(range(37))
BANK=(CH,)+tuple(tuple(k for k in CH if k!=e) for e in reversed(CH))
EXCLUDED=np.array([-1]+list(reversed(CH)))
NAT=('B0','B1','B2','B3');FIX=('B1','B2','B3')
POLICIES=[('natural',p) for p in NAT]+[('fixed36',p) for p in FIX]
IX=np.arange(N)


def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def all_hops():
    """Vectorize pinned channel_selection.py CSA #2; no random hops."""
    rev=np.array([int(f'{x:08b}'[::-1],2) for x in range(256)],dtype=np.uint32)
    cid=(AA>>16)^(AA&65535)
    def step(x):
        y=(rev[(x>>8)&255]<<8)|rev[x&255]
        return (17*y+cid)&65535
    state=np.arange(N,dtype=np.uint32)^cid
    for _ in range(3):state=step(state)
    prn=[state^cid]
    for _ in range(3):
        state=step(state);prn.append(state^cid)
    h=np.empty((len(BANK),N,4),dtype=np.uint8)
    for i,used in enumerate(BANK):
        used=np.array(used,dtype=int);n=len(used)
        mapped=np.full(37,-1,dtype=int);mapped[used]=np.arange(n)
        k=prn[0]%37
        ix=np.where(mapped[k]>=0,mapped[k],n*prn[0]//65536)
        h[i,:,0]=used[ix]
        d=max(1,min(3,n-5),min(11,(n-10)//2))
        for s in range(1,4):
            ix=(ix+d+prn[s]*(n-2*d+1)//65536)%n
            h[i,:,s]=used[ix]
    # Exact pinned scalar implementation parity checks: all-map 50-counter
    # block, plus deterministic scattered/wrap counters for every map.
    for i,used in enumerate(BANK):
        for c in (0,1,1000,1001,1049,15567,22836,41484,50419,57344,65520,65535):
            np.testing.assert_array_equal(h[i,c],csa2_channels(AA,c,used))
        np.testing.assert_array_equal(h[i,1000:1050],horizon(used,1000,50))
    return h


def distinct_sequences(h):
    codes=h[...,0].astype(np.uint32)
    for j in range(1,4):codes|=h[...,j].astype(np.uint32)<<(6*j)
    v,idx=np.unique(codes,return_inverse=True)
    seq=np.column_stack([(v>>(6*j))&63 for j in range(4)]).astype(np.uint8)
    return seq,idx.reshape(h.shape[:-1])


def load_F():
    exact=matrices()[2.]
    rows=sorted([r for r in read_csv(INPUT/'bridge_calibration_investigation/kernel_cells.csv')
                 if int(r['n'])==512],key=lambda r:tuple(int(r[k]) for k in ('channel','start_state','end_state')))
    bridge=np.array([float(r['Fhat']) for r in rows]).reshape(37,2,2)
    return {'bridge512':bridge,'exact':exact}


def event_risks(F,seq,idx):
    q=PI@F@ONE
    # Original score's independent scalar-row product, and 2-state forward
    # row product for Markov survival. Distinct ordered sequences score once.
    i=np.prod(q[seq],axis=1)
    u=np.broadcast_to(PI,(len(seq),2)).copy()
    for k in seq.T:u=np.einsum('...i,...ij->...j',u,F[k])
    m=u.sum(1)
    return i[idx],m[idx],q


def circular_mean(values,h=H):
    """Pinned optimization.py nonnegative suffix+prefix algorithm."""
    x=np.asarray(values,dtype=float);n=x.shape[-1]
    blocks=(n+h-1)//h
    padded=np.take(x,np.arange((blocks+1)*h)%n,axis=-1)
    v=padded.reshape(*x.shape[:-1],blocks+1,h)
    means=np.cumsum(v[...,:-1,::-1],axis=-1)[...,::-1]
    means[...,1:]+=np.cumsum(v[...,1:,:-1],axis=-1)
    return means.reshape(*x.shape[:-1],-1)[...,:n]/h


def guarded_means(events):
    """Adapt pinned _cycle_metrics threshold and near-minimum re-sums.

    No tolerance grants feasibility or merges an artificial tie; guards only
    request stable fsum. Reproduce its all-full Markov H50 direct re-summing.
    """
    means=[circular_mean(v) for v in events]
    resums={}
    def recalc(k,where):
        for m,c in zip(*np.nonzero(where)):
            means[k][m,c]=fsum(events[k][m,(c+np.arange(H))%N])/H
        return int(where.sum())
    for k in (0,1):resums[f'threshold_{k}']=recalc(k,abs(means[k]-EPS)<=1e-15)
    row=events[1][0]
    windows=np.lib.stride_tricks.sliding_window_view(np.r_[row,row[:H-1]],H)
    means[1][0]=np.fromiter((fsum(w)/H for w in windows),float,N)
    for k in (0,1):
        best=means[k][1:].min(0)
        near=means[k]<=best*(1+1e-12);near[0]=False
        resums[f'near_tie_{k}']=recalc(k,near&(near.sum(0)>1))
    return means,resums


def select(i,m,q):
    """Pinned select_static risk-only B0–B3 rows, bank is enabled-tuple order."""
    good36=tuple(sorted(sorted(CH,key=lambda k:(q[k],k))[:36]))
    b1=BANK.index(good36)
    b2=i[1:].argmin(0)+1;b3=m[1:].argmin(0)+1
    def natural(risk,row):
        return np.where(risk[0]<=EPS,0,np.where(risk[row,IX]<=EPS,row,-1))
    return np.stack([np.zeros(N,dtype=int),natural(i,b1),natural(i,b2),
                     natural(m,b3),np.full(N,b1),b2,b3]).astype(np.int8),b1


def selected_values(arr,choice):
    av=choice>=0
    out=np.full(N,np.nan);out[av]=arr[choice[av],IX[av]]
    return out


def policy_table(name,I,M,picks,b1):
    rows=[]
    for (scope,policy),ch in zip(POLICIES,picks):
        own=M if policy in ('B0','B3') else I
        ov=selected_values(own,ch);rv=selected_values(M,ch)
        av=ch>=0;op=av&(ov<=EPS);rp=av&(rv<=EPS)
        rows.append(dict(kernel=name,scope=scope,policy=policy,own_model='Markov' if policy in ('B0','B3') else 'independent',
                         b1_excluded=int(EXCLUDED[b1]),n_start=N,n37=int((ch==0).sum()),n36=int((ch>0).sum()),n_none=int((ch<0).sum()),
                         n_available=int(av.sum()),n_own_pass=int(op.sum()),n_ref_pass=int(rp.sum()),
                         own_coverage=op.mean(),ref_coverage=rp.mean(),n_false_pass=int((op&~rp).sum()),
                         n_false_reject_available=int((~op&rp).sum()),mean_own_risk_ppm=PPM*np.nanmean(ov),mean_ref_risk_ppm=PPM*np.nanmean(rv),
                         mean_ref_risk_pass_only_ppm=PPM*np.mean(rv[rp]) if rp.any() else np.nan,
                         max_ref_risk_available_ppm=PPM*np.nanmax(rv)))
    return rows


def main():
    h=all_hops();seq,idx=distinct_sequences(h)
    FS=load_F();data={};rows=[];screen=[];dis=[];cross=[];regret=[];examples=[];paired=[];lines=[]
    def report(s=''):
        print(s,flush=True);lines.append(s)
    report('Nominal static all-65,536 phase DATA audit, H50, original 38-map bank, p=.1 tau=2ms.')
    report(f'{h.shape[0]*h.shape[1]} map/event pairs, {len(seq)} distinct ordered 4-hop sequences; bank order full then exclude36..0.')
    report('B0 full always; B1 full or fixed marginal exclusion with IID screen; B2 IID risk; B3 Markov risk. No ACK objective/controller.')
    for name,F in FS.items():
        i,m,q=event_risks(F,seq,idx)
        (I,M),guard=guarded_means([i,m])
        picks,b1=select(I,M,q)
        data[name]=(I,M,picks,b1)
        ptab=policy_table(name,I,M,picks,b1);rows.extend(ptab)
        ip=I<=EPS;mp=M<=EPS
        b2,b3=picks[2],picks[3]
        b2v=selected_values(M,b2)
        sr=dict(kernel=name,map_windows=int(ip.size),independent_pass=int(ip.sum()),Markov_pass=int(mp.sum()),
                false_pass=int((ip&~mp).sum()),false_reject=int((~ip&mp).sum()),
                B2_false_pass=int(((b2>=0)&(b2v>EPS)).sum()),
                B2_unavailable_but_Markov_exists=int(((b2<0)&(b3>=0)).sum()),
                B2_full_pass_Markov_fail=int(((b2==0)&(M[0]>EPS)).sum()),
                n_B2_B3_natural_different=int((b2!=b3).sum()),
                full_map_Markov_pass=int(mp[0].sum()),full_map_independent_pass=int(ip[0].sum()),
                **guard)
        screen.append(sr)
        # Matched common-reference comparison: B3 vs B0/B1/B2 on the
        # same available starts, and B3 vs B1/B2 at mandatory K36.
        for scope,ref_idx,comparators in [('natural',3,[0,1,2]),('fixed36',6,[4,5])]:
            cb=picks[ref_idx];rb=selected_values(M,cb)
            for ic in comparators:
                ca=picks[ic];ra=selected_values(M,ca)
                common=(ca>=0)&(cb>=0)
                sameK=common&((ca==0)==(cb==0))
                both_pass=common&(ra<=EPS)&(rb<=EPS)
                delta=(ra-rb)
                if sameK.any():
                    assert delta[sameK].min()>=-1e-12
                paired.append(dict(kernel=name,scope=scope,policy_A=POLICIES[ic][1],policy_B='B3',
                                   common_available=int(common.sum()),same_cardinality=int(sameK.sum()),
                                   map_choice_diff_on_common=int(((ca!=cb)&common).sum()),
                                   A_pass_B_pass=int(both_pass.sum()),
                                   A_fail_B_pass=int((common&(ra>EPS)&(rb<=EPS)).sum()),
                                   A_pass_B_fail=int((common&(ra<=EPS)&(rb>EPS)).sum()),
                                   mean_A_Markov_ppm=PPM*np.mean(ra[common]),mean_B_Markov_ppm=PPM*np.mean(rb[common]),
                                   mean_A_minus_B_ppm=PPM*np.mean(delta[common]),
                                   same_K_mean_A_minus_B_ppm=PPM*np.mean(delta[sameK]) if sameK.any() else np.nan,
                                   A_full_B_reduced=int(((ca==0)&(cb>0)).sum()),
                                   A_reduced_B_full=int(((ca>0)&(cb==0)).sum())))
        report(f'\n{name}: B1 excludes {EXCLUDED[b1]}; full M/I passes {sr["full_map_Markov_pass"]}/{sr["full_map_independent_pass"]}; '
               f'bank M/I passes {sr["Markov_pass"]}/{sr["independent_pass"]}, false pass={sr["false_pass"]}, false reject={sr["false_reject"]}')
        for a in ptab:
            report(f'  {a["scope"]} {a["policy"]}: 37/36/none={a["n37"]}/{a["n36"]}/{a["n_none"]}, '
                   f'own/ref pass {a["n_own_pass"]}/{a["n_ref_pass"]}; false-pass {a["n_false_pass"]}, '
                   f'mean common M risk={a["mean_ref_risk_ppm"]:.10g} ppm')
    # Verify bridge results vs archived H50 forward-only tables.
    archive=read_csv(HERE/'archive_20B_H50_external_coverage.csv')
    lookup={(r['scope'],r['policy']):r for r in archive}
    keymap=('n37','n36','n_none','n_available','n_own_pass','n_ref_pass','n_false_pass')
    archive_check=[]
    for a in rows:
        if a['kernel']!='bridge512':continue
        ar=lookup[a['scope'],a['policy']]
        diffs={k:a[k]-int(ar[k]) for k in keymap}
        err_own=a['mean_own_risk_ppm']-PPM*float(ar['mean_own_risk'])
        err_ref=a['mean_ref_risk_ppm']-PPM*float(ar['mean_ref_risk'])
        archive_check.append(dict(scope=a['scope'],policy=a['policy'],**{k+'_diff':v for k,v in diffs.items()},
                                  mean_own_risk_ppm_difference=err_own,mean_ref_risk_ppm_difference=err_ref))
        assert all(v==0 for v in diffs.values()),(a['policy'],diffs)
    ars=read_csv(HERE/'archive_20B_H50_external_screening.csv')[0]
    for k in ('independent_pass','Markov_pass','false_pass','false_reject','B2_false_pass','B2_unavailable_but_Markov_exists','B2_full_pass_Markov_fail'):
        assert screen[0][k]==int(ars[k]),(k,screen[0][k],ars[k])
    report('\nBridge archive counts match for all seven B0–B3 natural/fixed rows and seven bank screening fields.')

    I0,M0,p0,_=data['bridge512'];I1,M1,p1,_=data['exact']
    # Per-map feasibility transfer between bridge M and exact M.
    for model,a,b in [('Markov',M0,M1),('independent',I0,I1)]:
        aa=a<=EPS;bb=b<=EPS
        for scope,ia,ib in [('full',aa[:1],bb[:1]),('whole_bank',aa,bb),('single_exclusion',aa[1:],bb[1:])]:
            cross.append(dict(comparison='bridge_to_exact_'+model,scope=scope,policy='',n_choices=ia.size,
                              bridge_pass=int(ia.sum()),exact_pass=int(ib.sum()),both_pass=int((ia&ib).sum()),
                              bridge_pass_exact_fail=int((ia&~ib).sum()),bridge_fail_exact_pass=int((~ia&ib).sum())))
    for (scope,policy),c0,c1 in zip(POLICIES,p0,p1):
        av0=c0>=0;av1=c1>=0
        a=selected_values(M0,c0);b=selected_values(M1,c0);e=selected_values(M1,c1)
        bridge_pass=av0&(a<=EPS);exact_pass=av0&(b<=EPS)
        cross.append(dict(comparison='bridge_choice_evaluation',scope=scope,policy=policy,n_choices=N,
                          bridge_pass=int(bridge_pass.sum()),exact_pass=int(exact_pass.sum()),both_pass=int((bridge_pass&exact_pass).sum()),
                          bridge_pass_exact_fail=int((bridge_pass&~exact_pass).sum()),
                          bridge_fail_exact_pass=int((~bridge_pass&exact_pass).sum())))
        changed=c0!=c1;both=av0&av1;samecard=both&((c0==0)==(c1==0))
        row=dict(scope=scope,policy=policy,all_disagreements=int(changed.sum()),
                 disagreement_pct=100*changed.mean(),bridge_available_exact_unavailable=int((av0&~av1).sum()),
                 bridge_unavailable_exact_available=int((~av0&av1).sum()),
                 bridge_full_exact_reduced=int(((c0==0)&(c1>0)).sum()),
                 bridge_reduced_exact_full=int(((c0>0)&(c1==0)).sum()),
                 different_reduced_map=int(((c0>0)&(c1>0)&changed).sum()),
                 both_available=int(both.sum()),same_cardinality_available=int(samecard.sum()),
                 both_available_same_choice=int((both&~changed).sum()),
                 mean_exact_risk_of_bridge_choice_ppm=PPM*np.nanmean(b),
                 mean_exact_risk_of_exact_choice_ppm=PPM*np.nanmean(e))
        dis.append(row)
        report(f'{scope} {policy}: bridge vs exact decisions differ {row["all_disagreements"]} ({row["disagreement_pct"]:.5g}%); '
               f'full→reduced {row["bridge_full_exact_reduced"]}, reduced→full {row["bridge_reduced_exact_full"]}, '
               f'different K36 {row["different_reduced_map"]}; bridge-choice passes bridge/exact M={bridge_pass.sum()}/{exact_pass.sum()}.')
        # Exact risk objective regret on common-cardinality, jointly exact-feasible
        # bridge vs exact B3: only B3 is an exact Markov risk optimizer. B2
        # optimizes independent risk and is deliberately compared separately.
        feasible_both=samecard&(b<=EPS)&(e<=EPS)
        if feasible_both.any():
            v=(b-e)[feasible_both]*PPM
            regret.append(dict(scope=scope,policy=policy,comparable=feasible_both.sum(),changed_and_comparable=(changed&feasible_both).sum(),
                               mean_exact_risk_delta_ppm=v.mean(),median_exact_risk_delta_ppm=np.median(v),
                               max_exact_risk_delta_ppm=v.max(),min_exact_risk_delta_ppm=v.min(),
                               positive_1e_minus_9_ppm=int((v>1e-9).sum()),
                               absolute_delta_above_1e_minus_6_ppm=int((abs(v)>1e-6).sum())))
            if policy=='B3':
                assert v.min()>-1e-8
                eligible=np.flatnonzero(feasible_both&changed)
                if len(eligible):
                    c=int(eligible[np.argmax((b-e)[eligible])])
                    examples.append(dict(scope=scope,policy=policy,kind='max_same_K_exact_regret',counter=c,
                                         bridge_excluded=int(EXCLUDED[c0[c]]),exact_excluded=int(EXCLUDED[c1[c]]),
                                         bridge_choice_bridge_risk_ppm=PPM*a[c],bridge_choice_exact_risk_ppm=PPM*b[c],
                                         exact_choice_exact_risk_ppm=PPM*e[c],exact_regret_ppm=PPM*(b[c]-e[c])))
        extra=np.flatnonzero(bridge_pass&~exact_pass)
        if len(extra):
            c=int(extra[np.argmax(b[extra])])
            examples.append(dict(scope=scope,policy=policy,kind='worst_bridge_pass_exact_fail',counter=c,
                                 bridge_excluded=int(EXCLUDED[c0[c]]),exact_excluded=int(EXCLUDED[c1[c]]) if c1[c]>=0 else -2,
                                 bridge_choice_bridge_risk_ppm=PPM*a[c],bridge_choice_exact_risk_ppm=PPM*b[c],
                                 exact_choice_exact_risk_ppm=PPM*e[c],exact_regret_ppm=PPM*(b[c]-e[c])))
    # B3 choice with reference exact feasible cardinality, separate from IID screen.
    b3b=p0[3];b3e=p1[3]
    report(f'Exact Markov full map pass={int((M1[0]<=EPS).sum())}; exact B3 feasibility={int((b3e>=0).sum())}; '
           f'bridge B3 choice exact-pass={int((selected_values(M1,b3b)<=EPS).sum())}.')
    write_csv('policy_summary.csv',rows);write_csv('screening_summary.csv',screen);write_csv('archive_parity.csv',archive_check)
    write_csv('choice_disagreements.csv',dis);write_csv('feasibility_transfer.csv',cross);write_csv('same_K_risk_deltas.csv',regret)
    write_csv('decision_examples.csv',examples);write_csv('matched_policy_objectives.csv',paired)
    np.savez_compressed(HERE/'choices.npz',bridge_choices=p0,exact_choices=p1,excluded=EXCLUDED,
                        scopes=np.array([a[0] for a in POLICIES]),policies=np.array([a[1] for a in POLICIES]))
    (HERE/'results.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
