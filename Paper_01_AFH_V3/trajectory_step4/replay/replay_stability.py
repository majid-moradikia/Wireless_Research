#!/usr/bin/env python3
"""Primary 8-ms stage 4, fixed stage3 protocol; independent training bank sensitivity.
All fresh schedules fitted/locked using train-only Q; comparison outcomes use common independent
high-res eval B64 and original 32 held histories. Nested eval low is a paired diagnostic only.
"""
from pathlib import Path
import sys,time,argparse,json,os
import numpy as np
import pandas as pd
from scipy.stats import t
from functools import lru_cache
HERE4=Path(__file__).resolve().parent
ROOT4=HERE4.parents[1]
STAGE3=ROOT4/'trajectory_step3'
sys.path.insert(0,str(STAGE3/'replay'))
from common import *
KD4=HERE4.parent/'calibration'
TAU=8000
NPLAN=120
COUNTERS=(TRUTH[:,None,None]+np.arange(NPLAN)[None,:,None]*H+L+np.arange(H)[None,None,:])%MOD
GROUPS=('old','train1','train2','train3')
HELD_FIELDS=('risk_ppm','risk_low_ppm','held_exceed_pct','held_exceed_low_pct','held_overshoot_ppm')
NEW_MODES=('high','low')
ARCH3=STAGE3/'replay/tau8000'
OLDQ=STAGE3/'calibration/Q_tau8000.npz'

@lru_cache(maxsize=14)
def plan_cached(u,cal):
    q=plan_for(int(u),cal)
    return q,encode(q)

def bank_file(group):return OLDQ if group=='old' else KD4/f'Q_{group}_tau8000.npz'
def read_bank(group,mode):
    path=bank_file(group)
    # Reading the held bank is deliberately never done in freeze_group().
    with np.load(path,allow_pickle=False) as zz:
        if group=='old':
            assert mode=='legacy'
            q=zz['Q'][0];n=zz['n'][0];c=zz['counts'][0];bits=zz['blocks'][0]
            f_given=zz['F'][0]
        else:
            q=zz[f'Q_{mode}'];n=zz[f'n_{mode}'];c=zz[f'counts_{mode}'];bits=zz['blocks'];f_given=zz[f'F_{mode}']
        assert q.shape==(3,len(bits),4,37,6) and n.shape==q.shape and c.shape==q.shape
        assert len(bits)==(64 if group=='eval' else 32)
        np.testing.assert_array_equal(zz['phase_quarters'],PHASES)
        assert bits.shape==(len(bits),592) and len(np.unique(bits,axis=0))==len(bits)
        assert np.min(c)>=0 and np.max(c-n)<=0 and n.min()>0
        np.testing.assert_allclose(q,c/n,rtol=1e-15,atol=1e-15)
        f=np.stack([kernel_from_q(v,TAU) for v in q])
        np.testing.assert_allclose(f,f_given,rtol=2e-13,atol=2e-15)
    return dict(q=q,f=f,bits=bits,sha=sha(path),n_min=int(n.min()),n_max=int(n.max()))

def lock_verify(folder):
    p=folder/'schedule_lock.json'
    d=json.loads(p.read_text())
    assert d['schedules_sha256']==sha(folder/'schedules.npz')
    assert d['factor_sha256']==sha(folder/'frozen_factor.json')
    with np.load(folder/'schedules.npz',allow_pickle=False) as z:
        A=z['active']
    for r in d['entries']:
        assert r['sha256']==arraysha(A[r['uid']-1,r['phase']-1,POLICIES.index(r['policy']),r['j']])
    return d

def old_lock():
    out=HERE4/'old';out.mkdir(exist_ok=True,parents=True)
    src=lock_verify(ARCH3)
    import shutil
    for fn in ('schedules.npz','frozen_factor.json','calibration.csv','calibration_cells.csv','schedule_lock.json'):
        dest=out/fn
        if not dest.exists():shutil.copyfile(ARCH3/fn,dest)
        assert sha(dest)==sha(ARCH3/fn)
    lock_verify(out)
    writej(out/'lock_origin.json',dict(source='Frozen Stage3 exact archived schedule bytes',source_Q_sha256=sha(OLDQ),source_schedule_sha256=src['schedules_sha256']))
    return out

def freeze_group(group,mode):
    assert group in GROUPS
    if group=='old':return old_lock()
    folder=HERE4/(group+'_'+mode)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'schedule_lock.json').exists():
        lock_verify(folder);return folder
    st=time.monotonic();bank=read_bank(group,mode)
    train_lut=[luts(f) for f in bank['f']]
    allcost=[];calrows=[]
    for u in UIDS:
        _,codes=plan_cached(int(u),True)
        for i,ph in enumerate(PHASES):
            ev=[s[codes] for s in train_lut[i]]
            ar=costs(*(scores(x,CAL) for x in ev));allcost.append(ar)
            for j,g in enumerate(GRID):
                calrows.append(dict(group=group,resolution=mode,uid=int(u),phase=int(ph),factor=float(g),frac36=float(ar[0][j,0]),changes=float(ar[0][j,1]),target_frac36=float(ar[1][0]),target_changes=float(ar[1][1])))
        print('CAL',group,mode,int(u),round(time.monotonic()-st,2),flush=True)
    sweep,target,factor=fit(allcost)
    pd.DataFrame(calrows).to_csv(folder/'calibration_cells.csv',index=False,float_format='%.17g')
    pd.DataFrame(dict(factor=GRID,frac36=sweep[:,0],changes=sweep[:,1])).to_csv(folder/'calibration.csv',index=False,float_format='%.17g')
    fz=dict(group=group,resolution=mode,tau_us=TAU,factor=factor,target_fraction=float(target[0]),target_changes=float(target[1]),n_links=21,n_histories=32,
        fit_frac36=float(sweep[int(round(factor*100))-1,0]),fit_changes=float(sweep[int(round(factor*100))-1,1]),
        calibration_sha256=sha(folder/'calibration.csv'),calibration_cells_sha256=sha(folder/'calibration_cells.csv'),Q_file_sha256=bank['sha'],train_bits_sha256=arraysha(bank['bits']),
        train_scores='TRAIN-only, shared bit block averaged after product; Stage3 ordered and RF-reset formulas',
        match_rule='Stage26 exact grid, abs frac gap first, abs changes gap second, larger factor, rounding gap 12 decimals')
    writej(folder/'frozen_factor.json',fz)
    active=np.empty((7,3,3,J,N),np.uint8)
    ds={k:np.empty((7,3,3,J,NPLAN),dtype=np.uint8) for k in ('chosen','changed','held','fallback','passed','raw')}
    locks=[]
    for u in UIDS:
        _,codes=plan_cached(int(u),False)
        for i,ph in enumerate(PHASES):
            ev=[s[codes] for s in train_lut[i]]
            sch=schedule(*(scores(x,TRUTH) for x in ev),factor)
            for k,name in enumerate(POLICIES):
                a,d=sch[name]
                active[u-1,i,k]=a
                for field in ds:ds[field][u-1,i,k]=d[field]
                for j in range(J):
                    locks.append(dict(group=group,resolution=mode,uid=int(u),phase=int(ph),j=j,policy=name,sha256=arraysha(a[j]),changes=int(d['changed'][j].sum()),frac36=float((a[j]!=0).mean()),fallback=int(d['fallback'][j].sum())))
        print('LOCK',group,mode,int(u),round(time.monotonic()-st,2),flush=True)
    np.savez_compressed(folder/'schedules.npz',active=active,**ds,uid=UIDS,phase=PHASES,policies=np.array(POLICIES),j=np.arange(J),tau_us=TAU)
    writej(folder/'schedule_lock.json',dict(factor_sha256=sha(folder/'frozen_factor.json'),schedules_sha256=sha(folder/'schedules.npz'),entries=locks))
    lock_verify(folder)
    print('LOCKED',group,mode,'factor',factor,'elapsed',round(time.monotonic()-st,2),flush=True)
    return folder

@lru_cache(maxsize=1)
def held_strata():
    # Reuse original frozen path bytes from Stage3; independently classify and verify archived path SHA.
    p=ARCH3/'held_paths_and_strata.npz'
    traffic=pd.read_csv(ARCH/'traffic.csv',float_precision='round_trip')
    with np.load(p,allow_pickle=False) as f:
        old=f['strata'];hist=[]
        for j in range(J):
            s=f[f'spans_{j}'];z,_,_,_=strata(s)
            h=traffic[(traffic.tau_us==TAU)&(traffic.j==j)].iloc[0].external_sha256
            assert arraysha(s.astype('<f8'))==h
            np.testing.assert_array_equal(z,old[j]);hist.append(z)
        z=np.stack(hist)
    print('all 32 original held continuous path hashes and 768000 support labels passed',flush=True)
    return z

def prep_pair(q):
    nb=len(q);assert q.shape==(nb,4,37,6)
    flat=np.ascontiguousarray(q.transpose(0,1,3,2).reshape(nb,4,K*Z))
    a=np.einsum('bi,bj->ijb',flat[:,0],flat[:,1],optimize=False).reshape((K*Z)**2,nb)
    b=np.einsum('bi,bj->ijb',flat[:,2],flat[:,3],optimize=False).reshape((K*Z)**2,nb)
    # A deterministic packed support mask identifies tuples whose product is
    # exactly zero for ALL shared held blocks. Never smooth/omit nonzero mass.
    assert nb in (32,64)
    ty=np.uint64 if nb==64 else np.uint32
    am=np.ascontiguousarray(np.packbits(a>0,axis=1,bitorder='little')).view(ty).reshape(-1)
    bm=np.ascontiguousarray(np.packbits(b>0,axis=1,bitorder='little')).view(ty).reshape(-1)
    return a,b,am,bm

def held_session(ch,z,pairs,qs,check=False):
    assert ch.shape==z.shape==(N,4)
    c=ch.astype(np.uint32)+37*z.astype(np.uint32)
    ec=(c[:,0]*222+c[:,1]).astype(np.uint64)*222**2+(c[:,2]*222+c[:,3]).astype(np.uint64)
    key,ix,count=np.unique(ec,return_inverse=True,return_counts=True)
    u=(key//222**2).astype(np.int64);v=(key%222**2).astype(np.int64)
    out=[]
    for pair,q in zip(pairs,qs):
        keep=(pair[2][u]&pair[3][v])!=0
        p=pair[0][u[keep]]*pair[1][v[keep]]
        bb=np.einsum('i,ib->b',count[keep],p,optimize=False)/N
        key_risk=np.zeros(len(key));key_risk[keep]=p.mean(axis=1)
        risk=key_risk[ix]
        np.testing.assert_allclose(bb.mean(),risk.mean(),rtol=1e-13,atol=1e-16)
        if check:
            # Independent unsplit four-slot product, every event/block on deterministic nine sessions.
            prod=np.ones((N,len(q)))
            for sl in range(4):prod*=q[:,sl,ch[:,sl],z[:,sl]].T
            np.testing.assert_allclose(prod.mean(axis=0),bb,rtol=1e-13,atol=1e-16)
            np.testing.assert_allclose(prod.mean(axis=1),risk,rtol=1e-13,atol=1e-16)
        out.append((risk,bb))
    return out

def mean_plan(vals):
    # Nonnegative finite mean. Guard all classification boundaries with exact
    # fsum (gamma_50*1e-4 <<1e-15), including diagnostic near thresholds.
    out=np.mean(vals,axis=-1)
    near=np.logical_or.reduce([np.abs(out-x)<=1e-15 for x in (50e-6,EPS,150e-6)])
    for idx in zip(*np.nonzero(near)):out[idx]=fsum(vals[idx])/H
    return out

def t_ci(h,b):
    # Mean of crossed array d_{history,block}; separate history and shared bank
    # components, summed variances (positive interaction counted twice).
    mu=float(h.mean())
    np.testing.assert_allclose(mu,b.mean(),rtol=1e-13,atol=1e-12)
    hse=float(h.std(ddof=1)/np.sqrt(len(h)));bse=float(b.std(ddof=1)/np.sqrt(len(b)))
    se=(hse*hse+bse*bse)**.5;tq=float(t.ppf(.975,len(h)-1))
    return dict(delta_ppm=mu,history_se_ppm=hse,bank_se_ppm=bse,history_lo_ppm=mu-tq*hse,history_hi_ppm=mu+tq*hse,crossed_sensitivity_lo_ppm=mu-tq*se,crossed_sensitivity_hi_ppm=mu+tq*se)

def evaluate(group,mode,evalbank=None):
    tf=time.monotonic()
    folder=HERE4/('old' if group=='old' else group+'_'+mode)
    if (folder/'completed.json').exists():
        return
    lock_verify(folder)
    factor=json.loads((folder/'frozen_factor.json').read_text())['factor']
    with np.load(folder/'schedules.npz',allow_pickle=False) as f:
        active=f['active'];ds={k:f[k] for k in ('chosen','changed','held','fallback','passed','raw')}
    train=read_bank(group,mode)
    # Frozen schedule/fit locks and fresh training bank are validated BEFORE opening held Q.
    assert json.loads((folder/'frozen_factor.json').read_text())['Q_file_sha256']==train['sha']
    if evalbank is None:
        evalbank=make_eval_context()
    hi,lo,evlu,pairs,st,cache=evalbank
    if group=='old':
        # Neither old train nor old Step3 held blocks are used in new eval.
        with np.load(OLDQ,allow_pickle=False) as f:
            oldbits=f['blocks'].reshape(-1,592)
        assert len(np.unique(np.vstack([oldbits,hi['bits']]),axis=0))==len(oldbits)+len(hi['bits'])
    assert len(np.unique(np.vstack([train['bits'],hi['bits']]),axis=0))==len(train['bits'])+len(hi['bits'])
    nb=len(hi['bits'])
    trainlut=[luts(f)[1] for f in train['f']]
    perb=np.empty((2,7,3,J,3,nb),float)
    # train/held-low/held-high model predicted windows chosen by training only
    score=np.empty((3,7,3,3,J,NPLAN))
    rows=[]
    for u in UIDS:
        plan,codes=plan_cached(int(u),False)
        for i,ph in enumerate(PHASES):
            for k,name in enumerate(POLICIES):
                c=ds['chosen'][u-1,i,k,:,:,None]
                ecodes=codes[c,COUNTERS]
                score[:,u-1,i,k]=np.stack([mean_plan(tab[ecodes]) for tab in (trainlut[i],evlu[1][i],evlu[0][i])])
                if name=='B5-R':
                    np.testing.assert_array_equal(score[0,u-1,i,k]<=EPS,ds['passed'][u-1,i,k].astype(bool))
            for j in range(J):
                for k,name in enumerate(POLICIES):
                    a=active[u-1,i,k,j]
                    ah=arraysha(a);key=(int(u),int(ph),j,ah)
                    if key not in cache:
                        hh=plan[a,INDICES[j]]
                        risk=held_session(hh,st[j],(pairs[0][i],pairs[1][i]),(hi['q'][i],lo['q'][i]),check=(u==1 and j==0))
                        stats=dict(risk_ppm=float(risk[0][0].mean()*1e6),risk_low_ppm=float(risk[1][0].mean()*1e6),held_exceed_pct=100*float((window_mean(risk[0][0])>EPS).mean()),
                                held_exceed_low_pct=100*float((window_mean(risk[1][0])>EPS).mean()),held_overshoot_ppm=float(np.maximum(window_mean(risk[0][0])-EPS,0).mean()*1e6))
                        cache[key]=np.stack([r[1]*1e6 for r in risk]),stats
                    held_byb,stats=cache[key]
                    perb[:,u-1,i,j,k]=held_byb
                    sw=score[:,u-1,i,k,j,:W]
                    rows.append(dict(group=group,resolution=mode,uid=int(u),phase=int(ph),j=j,policy=name,factor=factor if name=='B2-M' else 1.0,schedule_sha256=ah,
                        frac36=float((a!=0).mean()),changes=int(ds['changed'][u-1,i,k,j].sum()),guard_holds=int(ds['held'][u-1,i,k,j].sum()),
                        fallback_count=int(ds['fallback'][u-1,i,k,j].sum()),own_pass_pct=float(ds['passed'][u-1,i,k,j,:W].mean()*100),
                        train_common_pass_pct=float((sw[0]<=EPS).mean()*100),eval_common_pass_pct=float((sw[2]<=EPS).mean()*100),eval_low_common_pass_pct=float((sw[1]<=EPS).mean()*100),**stats))
            print('EVAL',group,mode,int(u),int(ph),round(time.monotonic()-tf,2),flush=True)
    z=pd.DataFrame(rows)
    assert len(z)==2016 and not z.duplicated(['uid','phase','j','policy']).any()
    z.to_csv(folder/'sessions.csv',index=False,float_format='%.17g')
    np.savez_compressed(folder/'per_block_session_risk.npz',risk_ppm=perb,eval_resolution=['high','low'],uid=UIDS,phase=PHASES,policy=POLICIES,j=np.arange(J),eval_blocks=hi['bits'])
    np.savez_compressed(folder/'chosen_plan_scores.npz',scores=score,score_sources=['train','eval_low','eval_high'],uid=UIDS,phase=PHASES,policy=POLICIES,j=np.arange(J))
    hh=perb.mean(axis=(1,2))  # high/low,J,policy,B
    d=hh[:,:,2:3,:]-hh[:,:,:2,:]
    np.savez_compressed(folder/'history_block_contrasts.npz',risks=hh,contrasts=d,eval_resolution=['high','low'],policy=POLICIES,comparators=POLICIES[:2],eval_blocks=hi['bits'],j=np.arange(J))
    summaries=[];paired=[]
    for k,name in enumerate(POLICIES):
        g=z[z.policy==name]
        h=hh[0,:,k,:]
        base=dict(group=group,resolution=mode,policy=name,factor=factor if name=='B2-M' else 1.0)
        summ=dict(**base,risk_ppm=float(h.mean()),risk_eval_low_ppm=float(hh[1,:,k,:].mean()),**{field:float(g[field].mean()) for field in ['frac36','changes','guard_holds','fallback_count','own_pass_pct','train_common_pass_pct','eval_common_pass_pct','eval_low_common_pass_pct','held_exceed_pct','held_exceed_low_pct','held_overshoot_ppm']})
        np.testing.assert_allclose(summ['risk_ppm'],g.risk_ppm.mean(),rtol=1e-13,atol=1e-12)
        summaries.append(summ)
    for i,name in enumerate(POLICIES[:2]):
        dt=d[0,:,i,:]
        dlo=d[1,:,i,:]
        r=t_ci(dt.mean(axis=1),dt.mean(axis=0))
        f5=summaries[2];fc=summaries[i];gap=100*(f5['frac36']-fc['frac36'])
        paired.append(dict(group=group,resolution=mode,comparison=f'B5-R minus {name}',factor=factor,b5r_ppm=f5['risk_ppm'],comparator_ppm=fc['risk_ppm'],
            relative_reduction_pct=-100*r['delta_ppm']/fc['risk_ppm'] if fc['risk_ppm']>0 else 0.,delta_frac36_pp=gap,match_within_1pp=abs(gap)<=1,
            delta_changes=f5['changes']-fc['changes'],eval_low_delta_ppm=float(dlo.mean()),paired_resolution_shift_ppm=float((dt-dlo).mean()),**r))
    p=pd.DataFrame(paired);s=pd.DataFrame(summaries)
    p.to_csv(folder/'paired.csv',index=False,float_format='%.17g');s.to_csv(folder/'summary.csv',index=False,float_format='%.17g')
    # Threshold diagnostic on B5-R chosen maps. Compare nested eval on SAME
    # choices, and train vs fresh high. No selection or guarantee.
    rows=[]
    sc=score[:,:,:,2,:,:] # source,uid,phase,j,tick
    for scope,ss in [('all_120_plans',sc),('119_complete_windows',sc[...,:W])]:
        a,b,c=ss.reshape(3,-1)
        for from_name,to_name,one,two in [('train','eval_high',a,c),('eval_low','eval_high',b,c)]:
            for selection,sel in [('all',np.ones(len(a),bool)),('near_source_50_150ppm',(one>=50e-6)&(one<=150e-6))]:
                x=one[sel];y=two[sel]
                rows.append(dict(group=group,resolution=mode,scope=scope,source_from=from_name,source_to=to_name,selection=selection,n=int(sel.sum()),
                    n_cross=int(((x<=EPS)!=(y<=EPS)).sum()),n_pass_to_fail=int(((x<=EPS)&(y>EPS)).sum()),n_fail_to_pass=int(((x>EPS)&(y<=EPS)).sum()),source_mean_ppm=float(x.mean()*1e6) if len(x) else None,target_mean_ppm=float(y.mean()*1e6) if len(x) else None))
    pd.DataFrame(rows).to_csv(folder/'thresholds.csv',index=False,float_format='%.17g')
    writej(folder/'completed.json',dict(group=group,resolution=mode,train_Q_sha256=train['sha'],eval_Q_sha256=hi['sha'],eval_bits_sha256=arraysha(hi['bits']),
        source_path_strata_sha256=sha(ARCH3/'held_paths_and_strata.npz'),factor=factor,B_train=len(train['bits']),B_eval=nb,n_sessions=2016,n_offered_per_policy=21*32*6000,
        schedule_lock_sha256=sha(folder/'schedule_lock.json'),elapsed_s=time.monotonic()-tf,files={pp.name:sha(pp) for pp in sorted(folder.iterdir()) if pp.is_file() and pp.name!='completed.json'}))
    print('COMPLETE',group,mode,p.to_string(index=False),flush=True)

def make_eval_context():
    h=read_bank('eval','high');l=read_bank('eval','low')
    np.testing.assert_array_equal(h['bits'],l['bits'])
    evlu=[[luts(f)[1] for f in d['f']] for d in (h,l)]
    pairs=[[prep_pair(q) for q in d['q']] for d in (h,l)]
    # Identical active schedule/session combinations reuse the same held risk:
    # calibration scores are NOT cached. Prior complete artifacts are bound to
    # the exact common eval Q and path hashes and supply no training data.
    cache={};path_sha=sha(ARCH3/'held_paths_and_strata.npz')
    for p in HERE4.iterdir():
        if not p.is_dir() or not (p/'completed.json').is_file():continue
        m=json.loads((p/'completed.json').read_text())
        assert m['eval_Q_sha256']==h['sha'] and m['eval_bits_sha256']==arraysha(h['bits']) and m['source_path_strata_sha256']==path_sha
        for fn in ('per_block_session_risk.npz','sessions.csv'):
            assert m['files'][fn]==sha(p/fn)
        with np.load(p/'per_block_session_risk.npz',allow_pickle=False) as rr:
            np.testing.assert_array_equal(rr['eval_blocks'],h['bits'])
            perb=rr['risk_ppm']
        stats=pd.read_csv(p/'sessions.csv',float_precision='round_trip')
        for r in stats.itertuples():
            key=(int(r.uid),int(r.phase),int(r.j),r.schedule_sha256)
            val=perb[:,r.uid-1,r.phase-1,r.j,POLICIES.index(r.policy)]
            sr={n:float(getattr(r,n)) for n in HELD_FIELDS}
            if key in cache:
                np.testing.assert_allclose(cache[key][0],val,rtol=2e-13,atol=1e-12)
                for k,v in sr.items():np.testing.assert_allclose(cache[key][1][k],v,rtol=2e-13,atol=1e-12)
            else:cache[key]=val.copy(),sr
    print('exact complete-artifact cache entries',len(cache),flush=True)
    return h,l,evlu,pairs,held_strata(),cache

def aggregate():
    done={p.name:p for p in HERE4.iterdir() if p.is_dir() and (p/'completed.json').exists()}
    if not done:return
    for name in ('paired','summary','thresholds'):
        pd.concat([pd.read_csv(p/f'{name}.csv') for p in done.values()],ignore_index=True).to_csv(HERE4/f'{name}_all.csv',index=False,float_format='%.17g')
    # Schedule disagreement and paired risk shift across all locked schedules
    # on same eval high bank. Within-train high vs low is resolution pairing.
    rows=[];prev={}
    for k,p in done.items():
        with np.load(p/'schedules.npz') as f:a=f['active'];c=f['chosen']
        with np.load(p/'history_block_contrasts.npz') as f:d=f['contrasts'];h=f['risks'];bits=f['eval_blocks']
        prev[k]=(a,c,d,h,bits)
    for i,(name,(a,c,d,h,bits)) in enumerate(prev.items()):
        for other,(aa,cc,dd,hh,bitss) in list(prev.items())[:i]:
            np.testing.assert_array_equal(bits,bitss)
            for k,pol in enumerate(POLICIES):
                disagreement=float((a[:,:,k]!=aa[:,:,k]).mean()*100)
                cd=float((c[:,:,k]!=cc[:,:,k]).mean()*100)
                delta=h[0,:,k,:]-hh[0,:,k,:]
                rows.append(dict(a=name,b=other,policy=pol,active_map_disagree_pct=disagreement,chosen_tick_disagree_pct=cd,held_risk_shift_ppm=float(delta.mean())))
            delta=d[0,:,1,:]-dd[0,:,1,:]
            tr=t_ci(delta.mean(axis=1),delta.mean(axis=0))
            rows.append(dict(a=name,b=other,policy='MATCHED_CONTRAST_SHIFT',held_risk_shift_ppm=tr['delta_ppm'],**{k:v for k,v in tr.items() if k!='delta_ppm'}))
    if rows:pd.DataFrame(rows).to_csv(HERE4/'schedule_disagreement_and_contrast_shifts.csv',index=False,float_format='%.17g')
    print('aggregate complete',list(done),flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--groups',nargs='+',default=list(GROUPS));a.add_argument('--modes',nargs='+',default=list(NEW_MODES))
    a.add_argument('--wait',action='store_true');a.add_argument('--freeze-only',action='store_true')
    a.add_argument('--no-aggregate',action='store_true');a.add_argument('--aggregate-only',action='store_true')
    ar=a.parse_args()
    if ar.aggregate_only:aggregate();return
    ctx=None
    for group in ar.groups:
        if ar.wait:
            while not bank_file(group).is_file():time.sleep(2)
        modes=['legacy'] if group=='old' else ar.modes
        # Lock both high and low TRAIN-ONLY first before using fresh held Q.
        for mode in modes:
            freeze_group(group,mode)
        if ar.freeze_only:continue
        if ar.wait:
            while not bank_file('eval').is_file():time.sleep(2)
        if ctx is None:ctx=make_eval_context()
        for mode in modes:
            evaluate(group,mode,ctx)
            if not ar.no_aggregate:aggregate()
if __name__=='__main__':main()
