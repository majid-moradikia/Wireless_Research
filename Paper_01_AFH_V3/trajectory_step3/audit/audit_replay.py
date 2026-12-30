#!/usr/bin/env python3
"""Independent crossed inference + exact replay checks; no heldout tuning."""
from pathlib import Path
import argparse,hashlib,json,math,bisect,sys
import numpy as np
import pandas as pd
from scipy.stats import t
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
D=HERE.parent
B=J=32
N=6000
POLS=('B2-A','B2-M','B5-R')
COMPARE=(0,1)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arraysha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def inference(x,L,alpha=.05):
    """x [B,J] crossed observations; each cell bounded in [-L_j,L_j]."""
    x=np.asarray(x,float);L=np.asarray(L,float)
    B,J=x.shape
    assert L.shape==(J,) and np.isfinite(x).all() and (np.abs(x)<=L+1e-9).all()
    mu=x.mean()
    u=x.mean(1); v=x.mean(0)
    assert B>1 and J>1
    seb=u.std(ddof=1)/np.sqrt(B);seh=v.std(ddof=1)/np.sqrt(J)
    se=np.hypot(seb,seh)
    crit=t.ppf(1-alpha/2,min(B,J)-1)
    crit_2=t.ppf(1-alpha/4,min(B,J)-1)
    # bounded differences: independent row/bank and column/history units,
    # changing all crossed cells in one row or one column, respectively
    c2=B*(2*L.mean()/B)**2+np.sum((2*L/J)**2)
    conservative=np.sqrt(.5*np.log(2/alpha)*c2)
    conservative_2=np.sqrt(.5*np.log(4/alpha)*c2)
    # no p=0 claim with degenerate sample variance
    p=float(2*t.sf(abs(mu/se),min(B,J)-1)) if se else float('nan')
    return dict(delta_ppm=mu,se_history=seh,history_lo=mu-crit*seh,history_hi=mu+crit*seh,
      se_bank=seb,bank_lo=mu-crit*seb,bank_hi=mu+crit*seb,se_crossed=se,
      cross_lo=mu-crit*se,cross_hi=mu+crit*se,
      cross_sim2_lo=mu-crit_2*se,cross_sim2_hi=mu+crit_2*se,
      approx_p_cross=p,mcdiarmid_lo=max(-L.mean(),mu-conservative),mcdiarmid_hi=min(L.mean(),mu+conservative),
      mcdiarmid_sim2_lo=max(-L.mean(),mu-conservative_2),mcdiarmid_sim2_hi=min(L.mean(),mu+conservative_2),
      max_range_bound_ppm=L.mean(),bank_loo_min=((B*mu-u)/(B-1)).min(),bank_loo_max=((B*mu-u)/(B-1)).max(),
      hist_loo_min=((J*mu-v)/(J-1)).min(),hist_loo_max=((J*mu-v)/(J-1)).max(),
      n_bank_negative=int((u<0).sum()),n_hist_negative=int((v<0).sum()),
      n_bank_zero=int((u==0).sum()),n_hist_zero=int((v==0).sum()))
def variance_check():
    # exact random effects under fixed, heterogeneous start j
    # X_bj=mu_j+a_j U_b+b_j V_j+c_j U_b V_j, independent scalars standard normal
    rg=np.random.default_rng(817)
    J=B=32
    j=np.linspace(-1,1,J);mu=2*j;a=1.4+.1*j;b=.6+.3*j;c=.8-.2*j
    exact=a.mean()**2/B+np.sum(b*b)/J**2+np.sum(c*c)/(B*J**2)
    # Exact expectation of row+column components incl fixed-start heterog
    erow=a.mean()**2/B+np.sum(c*c)/(B*J**2)
    ecol=np.sum(b*b+c*c/B)/J**2+(mu.var(ddof=1)+a.var(ddof=1)/B)/J
    m=12_000
    U=rg.normal(size=(m,B,1));V=rg.normal(size=(m,1,J))
    X=mu+a*U+b*V+c*U*V
    var=X.mean((1,2)).var(ddof=1)
    rowv=X.mean(2).var(axis=1,ddof=1).mean()/B
    colv=X.mean(1).var(axis=1,ddof=1).mean()/J
    np.testing.assert_allclose(var,exact,rtol=.05)
    np.testing.assert_allclose([rowv,colv],[erow,ecol],rtol=.05)
    print('Variance synthetic fixed-column case exact,MC',exact,var,
      'E row var est,MC',erow,rowv,'E col var est,MC',ecol,colv,
      'expected combined conservative',erow+ecol)
def classify(spans):
    # Independent interval logic: compare count of individual ON starts/ends.
    # Half-open ON intervals, post-jump state; no-jump support iff zero transition count.
    left=np.arange(N)[:,None]*10000+np.arange(4)[None,:]*1000
    right=left+570
    s,e=np.asarray(spans).T
    sl=np.searchsorted(s,left,'right');el=np.searchsorted(e,left,'right')
    sr=np.searchsorted(s,right,'right');er=np.searchsorted(e,right,'right')
    x=sl-el;y=sr-er;cnt=(sr-sl)+(er-el)
    assert np.all((x==0)|(x==1)) and np.all((y==0)|(y==1))
    z=np.where(cnt==0,x,2+2*x+y)
    return z,cnt
def audit_bank(tau):
    q=np.load(D/'calibration'/f'Q_tau{tau}.npz',allow_pickle=False)
    assert q['Q'].shape==(2,3,B,4,37,6)
    assert np.array_equal(q['Q'],q['counts']/q['n'])
    assert len(np.unique(q['blocks'].reshape(2*B,592),axis=0))==2*B
    # independent closed form of weights and gap, no imported model
    pi=np.array([.9,.1])
    transition=lambda h: np.tile(pi,(2,1))+np.exp(-h/tau)*(np.eye(2)-np.tile(pi,(2,1)))
    atom=np.exp(-np.array([.1,.9])*570/tau);d=transition(570)-np.diag(atom)
    C=np.zeros((6,2,2))
    for x in (0,1):
        C[x,x]=atom[x]*transition(430)[x]
        for y in (0,1): C[2+2*x+y,x]=d[x,y]*transition(430)[y]
    F=np.einsum('...z,zxy->...xy',q['Q'],C)
    np.testing.assert_allclose(F,q['F'],atol=2e-15,rtol=1e-13)
    assert np.max(F-transition(1000))<2e-15
    return q
def full_direct_one(tau,q,active,st,r):
    """3 predeclared fixed cells, all 6000 events, scalar CSA#2 oracle."""
    orig=ROOT/'review_gate/simulation/Paper_01_AFH'
    sys.path.insert(0,str(orig/'src'))
    from afh.channel_selection import csa2_channels
    from afh.optimization import BANK
    proto=json.loads((orig/'scripts/stage23/protocol23.json').read_text())
    # fixed (uid=1,phase=1,j=0) and all 3 policies; no outcome-selected cell.
    u,i,j=0,0,0
    aa=int(proto['test_aa_hex'][1],16)
    for k,pol in enumerate(POLS):
        ch=np.array([csa2_channels(aa,j*2048+ev,BANK[int(m)],4) for ev,m in enumerate(active[u,i,k,j])])
        score=np.ones((B,N))
        for slot in range(4):score*=q['Q'][1,i,:,slot][...,ch[:,slot],st[j,:,slot]]
        check=score.mean(axis=1)*1e6
        np.testing.assert_allclose(check,r[u,i,j,k],rtol=3e-13,atol=1e-10)
    print(tau,'independent scalar full-session ordered hops + raw per-block product 3/3 PASS')
def audit_tau(tau):
    folder=D/'replay'/f'tau{tau}'
    assert (folder/'completed.json').exists()
    meta=json.loads((folder/'completed.json').read_text())
    for name,v in meta['files'].items(): assert sha(folder/name)==v,name
    q=audit_bank(tau)
    assert meta['q_sha256']==sha(D/'calibration'/f'Q_tau{tau}.npz')
    assert arraysha(q['blocks'][0])==meta['train_bits_sha256']
    assert arraysha(q['blocks'][1])==meta['eval_bits_sha256']
    # independent exact fraction-first, changes-second, factor-last matching
    fz=json.loads((folder/'frozen_factor.json').read_text())
    cal=pd.read_csv(folder/'calibration.csv',float_precision='round_trip')
    cal=cal.sort_values('factor')
    assert len(cal)==100
    np.testing.assert_allclose(cal.factor,np.arange(1,101)/100,atol=1e-16)
    fit=min(cal.itertuples(),key=lambda a:(round(abs(a.frac36-fz['target_fraction']),12),
        round(abs(a.changes-fz['target_changes']),12),-a.factor))
    assert fit.factor==fz['factor']
    lock=json.loads((folder/'schedule_lock.json').read_text())
    assert sha(folder/'schedules.npz')==lock['schedules_sha256']
    assert sha(folder/'frozen_factor.json')==lock['factor_sha256']
    sch=np.load(folder/'schedules.npz');active=sch['active']
    assert active.shape==(7,3,3,J,N)
    assert (active[...,:5]==0).all()
    for ent in lock['entries']:
        u,i,j,k=ent['uid']-1,ent['phase']-1,ent['j'],POLS.index(ent['policy'])
        assert arraysha(active[u,i,k,j])==ent['sha256']
        assert np.mean(active[u,i,k,j]!=0)==ent['frac36']
        assert np.count_nonzero(np.diff(active[u,i,k,j]))==ent['changes']
    # Check 768k physical supports each tau, complete independent interval classification.
    z=np.load(folder/'held_paths_and_strata.npz',allow_pickle=False)
    s=z['strata'];assert s.shape==(J,N,4)
    gold=pd.read_csv(ROOT/'vic_review/stage26/traffic.csv',float_precision='round_trip')
    for j in range(J):
        spans=z[f'spans_{j}']
        zz,cnt=classify(spans)
        np.testing.assert_array_equal(zz,s[j])
        assert arraysha(spans.astype('<f8'))==gold[(gold.tau_us==tau)&(gold.j==j)].iloc[0].external_sha256
    rdata=np.load(folder/'per_block_session_risk.npz');r=rdata['risk_ppm']
    assert r.shape==(7,3,J,3,B) and (r>=0).all() and (r<=1e6).all()
    np.testing.assert_array_equal(rdata['eval_blocks'],q['blocks'][1])
    raw=pd.read_csv(folder/'sessions.csv',float_precision='round_trip')
    assert len(raw)==7*3*J*3 and not raw.duplicated(['uid','phase','j','policy']).any()
    assert (raw.n_frames==N).all() and (raw.n_complete==119).all() and (raw.c0==raw.j*2048).all()
    for x in raw.itertuples():
        u,i,j,k=x.uid-1,x.phase-1,x.j,POLS.index(x.policy)
        np.testing.assert_allclose(r[u,i,j,k].mean(),x.risk_ppm,rtol=1e-13,atol=1e-10)
        np.testing.assert_allclose(np.mean(active[u,i,k,j]!=0),x.frac36,atol=1e-15)
        assert (x.factor==fz['factor'] if k==1 else x.factor==1)
    full_direct_one(tau,q,active,s,r)
    h=r.mean(axis=(0,1));dr=np.load(folder/'history_block_contrasts.npz')
    np.testing.assert_allclose(h,dr['risk_ppm'],rtol=1e-14,atol=1e-10)
    out=[]
    for k in COMPARE:
        d=(h[:,2]-h[:,k]).T # b,j
        np.testing.assert_allclose(d.T,dr['d_ppm'][k],rtol=1e-14,atol=1e-10)
        # If map is the same in both policies, exact same hopping tuple at that
        # counter and link; risk difference identically zero. Different maps
        # may produce identical hops, so bound using differing-map fraction
        # is valid and conservative without another hopping computation.
        L=1e6*np.mean(active[:,:,2]!=active[:,:,k],axis=(0,1,3))
        stat=inference(d,L)
        fracgap=100*(np.mean(active[:,:,2]!=0)-np.mean(active[:,:,k]!=0))
        match=abs(fracgap)<=1
        out.append(dict(tau_us=tau,comparator=POLS[k],factor=fz['factor'],delta_frac36_pp=fracgap,
            matched_cost=bool(match and k==1),**stat))
    print(tau,'PASS hashes, schedule locks, factor / matching, complete 768k stratum classification, all paired risks')
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--taus',nargs='+',type=int,default=(8000,250,2000))
    args=p.parse_args();variance_check()
    out=[]
    for tau in args.taus:
        if (D/'replay'/f'tau{tau}'/'completed.json').exists():out.extend(audit_tau(tau))
        else:print('wait for replay outputs',tau)
    if out:
        df=pd.DataFrame(out)
        df.to_csv(HERE/'crossed_inference.csv',index=False,float_format='%.17g')
        print(df[['tau_us','comparator','factor','delta_frac36_pp','delta_ppm','history_lo','history_hi','bank_lo','bank_hi','cross_lo','cross_hi','cross_sim2_lo','cross_sim2_hi','mcdiarmid_lo','mcdiarmid_hi','n_bank_negative','n_hist_negative']].to_string(index=False))
    print('ALL AVAILABLE CHECKS PASS')
if __name__=='__main__':main()
