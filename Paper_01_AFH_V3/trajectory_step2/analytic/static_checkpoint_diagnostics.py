"""Fixed-schedule diagnostics using all37 fresh-block trajectory kernel estimates.
Not a new shared-population or adaptive AFH result. 95% simultaneous calibration
envelope applies to this finite bank and fixed traffic/PHY only.
"""
from pathlib import Path
import sys,csv,json
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'review_gate/wireless/pinned'))
from channel_selection import csa2_channels
AA=0x8E89BED6; P=.1; pi=np.array([1-P,P]); horizon=50
STARTS=[1000,15567,57344]; omits=[-1]+list(range(37))
taus=[250,2000,8000]

def score(F,hops):
    v=np.broadcast_to(pi,(len(hops),2)).copy()
    for j in range(hops.shape[1]):
        v=np.einsum('ni,nij->nj',v,F[hops[:,j]])
    return v.sum(1).mean()

def main():
    rr=[]
    for tau in taus:
        f=ROOT/f'trajectory_step2/kernel/iid_tau{tau}.npz'
        if not f.exists(): continue
        z=np.load(f,allow_pickle=False); assert np.array_equal(z['channels'],np.arange(37))
        F,L,U=(z[key][0] for key in ('F','F_sim_lo','F_sim_hi'))
        assert np.all(L<=F+1e-13) and np.all(F<=U+1e-13)
        assert np.max(F-z['P'])<1e-12 and np.min(F)>=-1e-12
        q=F.sum(2)@pi
        for c0 in STARTS:
            for omit in omits:
                used=[i for i in range(37) if i!=omit]
                hops=np.array([csa2_channels(AA,i,used,4) for i in range(c0,c0+horizon)])
                nominal=score(F,hops);lo=score(L,hops);hi=score(U,hops)
                assert lo<=nominal+1e-13<=hi+1e-13
                independent=float(np.prod(q[hops],axis=1).mean())
                rr.append(dict(tau_us=tau,start=c0,omitted_channel=omit,nominal_ppm=1e6*nominal,
                    simultaneous_lo_ppm=1e6*lo,simultaneous_hi_ppm=1e6*hi,
                    iid_rf_reset_ppm=1e6*independent,
                    model_conditional_classification="resolved feasible" if hi<=1e-4 else "resolved infeasible" if lo>1e-4 else "unresolved",
                    scope='fresh independent guarded blocks only; illustrative fixed maps, no adaptive replay'))
    if not rr: raise RuntimeError("no validated corrected fresh-block checkpoint")
    with (HERE/'static_checkpoint_diagnostics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
    for r in rr:
        if r['omitted_channel']==-1: print(r)
    print("All",len(rr),"fixed candidate risk intervals valid. Explicit fresh-block diagnostic; no adaptive or shared-population claim.")
if __name__=='__main__': main()
