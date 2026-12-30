#!/usr/bin/env python3
"""Recreate pinned historical PER-based Stage26 calibration/schedules, not new waveform model."""
import argparse,time
import pandas as pd
from common import *
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--taus',nargs='+',type=int,default=[2000,8000])
    args=ap.parse_args()
    ref_session=pd.read_csv(ARCH/'sessions.csv',float_precision='round_trip')
    ref_curve=pd.read_csv(ARCH/'calibration.csv',float_precision='round_trip')
    ref_fact=json.loads((ARCH/'frozen_factors.json').read_text())['settings']
    hist=pd.read_csv(ARCH/'traffic.csv',float_precision='round_trip')
    out=[]
    t0=time.monotonic()
    for tau in args.taus:
        # Reexecute physical path draws and exact external historical hash.
        for j in range(J):
            a=exact_spans(tau,j)
            g=hist[(hist.tau_us==tau)&(hist.j==j)].iloc[0]
            assert arraysha(a.astype('<f8'))==g.external_sha256,(tau,j)
            z,n,x,y=strata(a)
            assert z.shape==(N,4)
        print('historical external path hashes 32/32 for tau',tau,flush=True)
        f=[models.forward(p,p=.1,tau=tau)[1] for p in PHASES]
        # Historical original scalar bridge score uses original operation
        # order; independently compare dense to original full map arrays.
        lut=[luts(np.broadcast_to(a,(1,4,37,2,2))) for a in f]
        allcost=[]
        max_event_diff=0.
        for u in UIDS:
            plan=plan_for(u,True);codes=encode(plan)
            for i,p in enumerate(PHASES):
                orig=models.event_tables(plan,(PI,f[i]))
                for v,w in zip(orig,[l[codes] for l in lut[i]]):
                    max_event_diff=max(max_event_diff,float(np.max(np.abs(v-w))))
                    np.testing.assert_allclose(v,w,rtol=2e-13,atol=1e-15)
                allcost.append(costs(*(scores(v,CAL) for v in orig)))
            print('old calibration CID',int(u),'tau',tau,'elapsed',time.monotonic()-t0,flush=True)
        sweep,target,factor=fit(allcost)
        g=ref_curve[ref_curve.tau_us==tau].sort_values('factor')
        np.testing.assert_allclose(sweep,g[['frac36','changes']].to_numpy(),atol=1e-12,rtol=1e-12)
        gold=ref_fact[str(tau)]
        assert factor==gold['factor']
        np.testing.assert_allclose(target,[gold['target_fraction'],gold['target_changes']],atol=1e-12,rtol=1e-12)
        ncheck=0
        for u in UIDS:
            plan=plan_for(u,False);codes=encode(plan)
            for i,p in enumerate(PHASES):
                orig=models.event_tables(plan,(PI,f[i]))
                for v,w in zip(orig,[l[codes] for l in lut[i]]):
                    max_event_diff=max(max_event_diff,float(np.max(np.abs(v-w))))
                    np.testing.assert_allclose(v,w,rtol=2e-13,atol=1e-15)
                sch=schedule(*(scores(v,TRUTH) for v in orig),factor)
                for name,(active,d) in sch.items():
                    g=ref_session[(ref_session.tau_us==tau)&(ref_session.uid==u)&(ref_session.phase==p)&(ref_session.policy==name)].sort_values('j')
                    assert len(g)==J
                    for j,r in enumerate(g.itertuples(index=False)):
                        assert arraysha(active[j])==r.schedule_sha256,(tau,u,p,name,j)
                        assert int(d['changed'][j].sum())==r.changes
                        assert int(d['held'][j].sum())==r.guard_holds
                        assert int(d['fallback'][j].sum())==r.fallback_count
                        assert abs((active[j]!=0).mean()-r.frac36)<1e-14
                        ncheck+=1
            print('old held CID',int(u),'tau',tau,'elapsed',time.monotonic()-t0,flush=True)
        out.append(dict(tau_us=tau,histories_sha_matches=32,archived_schedule_sha_matches=ncheck,
                    calibration_curve_rows=100,factor=factor,target_fraction=float(target[0]),max_dense_vs_original_event_abs=max_event_diff,
                    elapsed_s=time.monotonic()-t0))
        writej(HERE/'original_parity.json',out)
        assert ncheck==21*J*3
        print('PASS ORIGINAL tau',tau,out[-1],flush=True)
if __name__=='__main__':main()
