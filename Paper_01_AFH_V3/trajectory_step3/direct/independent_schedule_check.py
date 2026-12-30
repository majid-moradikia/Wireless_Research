"""Independent guard parity for legacy original and new candidate; no held risk."""
import sys,json,time
from pathlib import Path
import pandas as pd
import numpy as np
PTH=Path(__file__).resolve().parent
ROOT=PTH.parents[1];sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
from common import *
t0=time.monotonic();uid=1;ph=1
plan=plan_for(uid,False);code=encode(plan)
def verify(ev,starts):
    exact=models.tick_scores(ev,starts);fast=scores(ev,starts)
    # Compare all decisions, guards, fallback, and expanded active maps
    ee=policy.schedule(exact,GRID);ff=policy.schedule(fast,GRID)
    for name in ee:np.testing.assert_array_equal(ee[name],ff[name],err_msg=name)
    return float(np.max(abs(exact-fast))),ee
# Historical known factor only for the independent old check.
f=models.forward(ph,p=.1,tau=2000)[1]
legacy=models.event_tables(plan,(PI,f))
hist=pd.read_csv(ARCH/'sessions.csv',float_precision='round_trip')
legacy_checks=[];maxerr=[]
for ev in legacy:
    err,dee=verify(ev,TRUTH);maxerr.append(err);legacy_checks.append(dee)
cnt=0
for ii,name in enumerate(POLICIES):
    a,idx=(legacy_checks[1],99) if ii==2 else (legacy_checks[0],39 if ii==1 else 99)
    active=policy.expand(a['chosen'][idx])
    g=hist[(hist.tau_us==2000)&(hist.uid==uid)&(hist.phase==ph)&(hist.policy==name)].sort_values('j')
    for j,r in enumerate(g.itertuples(index=False)):
        assert arraysha(active[j])==r.schedule_sha256
        assert int(a['changed'][idx,j].sum())==r.changes
        cnt+=1
print('legacy archived schedule checks',cnt,'absolute scores',maxerr,flush=True)
# Candidate independent exact fsum verification on held counter grid, but no
# held paths or held Q inspection. Scoring Q train only.
q=np.load(ROOT/'trajectory_step3/calibration/Q_tau8000.npz')['Q'][0,0]
ff=kernel_from_q(q,8000);LUT=luts(ff);newerr=[]
for x in LUT:
    err,_=verify(x[code],TRUTH);newerr.append(err)
out=dict(pass_all=True,old_tau_us=2000,new_tau_us=8000,uid=uid,phase=ph,archived_schedule_hashes=cnt,
         guard_old_max_abs_diff=maxerr,guard_new_max_abs_diff=newerr,all100_factor_exact_decision_parity=True,elapsed_s=time.monotonic()-t0)
(PTH/'schedule_parity.json').write_text(json.dumps(out,indent=2)+'\n')
print(out,flush=True)
