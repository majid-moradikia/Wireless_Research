#!/usr/bin/env python3
"""Train/eval-bank B5-R predictive risk near internal threshold.
No tuning, held CTMC risk or packet-error certification. 120 planning
windows per session, including final 50-event forecast past the offered tail.
"""
import argparse
import pandas as pd
from common import *
from run_replay import load_q,KD
def run(tau):
    folder=HERE/f'tau{tau}'
    assert (folder/'completed.json').exists()
    lock=json.loads((folder/'schedule_lock.json').read_text())
    assert lock['schedules_sha256']==sha(folder/'schedules.npz')
    z=np.load(folder/'schedules.npz',allow_pickle=False)
    q,f,bits,qhash=load_q(tau,KD)
    assert qhash==json.loads((folder/'frozen_factor.json').read_text())['Q_file_sha256']
    # Chosen B5-R policy only. Exact fsum of actual selected map score
    # forecast horizon from each activation (no truncation to held session).
    tr=[luts(f[0,i])[1] for i in range(3)]
    ev=[luts(f[1,i])[1] for i in range(3)]
    counter=(TRUTH[:,None,None]+np.arange(120)[None,:,None]*50+5+np.arange(50)[None,None,:])%MOD
    rows=[]
    for u in UIDS:
        code=encode(plan_for(u,False))
        for i,ph in enumerate(PHASES):
            chosen=z['chosen'][u-1,i,2]
            ids=code[chosen[:,:,None],counter]
            a=np.fromiter(map(fsum,tr[i][ids].reshape(-1,50)),float,count=J*120).reshape(J,120)/50
            b=np.fromiter(map(fsum,ev[i][ids].reshape(-1,50)),float,count=J*120).reshape(J,120)/50
            decisions=z['passed'][u-1,i,2].astype(bool)
            np.testing.assert_array_equal(a<=EPS,decisions)
            for j in range(J):
                for t in range(120):
                    rows.append(dict(tau_us=tau,uid=int(u),phase=int(ph),j=j,tick=t,map=int(chosen[j,t]),
                         train_score_ppm=float(a[j,t]*1e6),eval_score_ppm=float(b[j,t]*1e6),
                         train_pass=bool(a[j,t]<=EPS),eval_pass=bool(b[j,t]<=EPS),
                         near=bool(50e-6<=a[j,t]<=150e-6),complete_activation_window=t<119))
    df=pd.DataFrame(rows)
    assert len(df)==21*J*120
    df.to_csv(folder/'b5r_threshold_bank_windows.csv',index=False,float_format='%.17g')
    s=[]
    for complete,g in [('all_120_plans',df),('119_complete_windows',df[df.complete_activation_window])]:
        h=g[g.near]
        pass_then_fail=h.train_pass & ~h.eval_pass
        fail_then_pass=~h.train_pass & h.eval_pass
        s.append(dict(tau_us=tau,scope=complete,n_windows=len(g),n_near=len(h),
            n_cross=int((h.train_pass!=h.eval_pass).sum()),
            fraction_cross=(float((h.train_pass!=h.eval_pass).mean()) if len(h) else None),
            n_train_pass_eval_fail=int(pass_then_fail.sum()),n_train_fail_eval_pass=int(fail_then_pass.sum()),
            mean_train_near_ppm=float(h.train_score_ppm.mean()) if len(h) else None,
            mean_eval_near_ppm=float(h.eval_score_ppm.mean()) if len(h) else None))
    pd.DataFrame(s).to_csv(folder/'b5r_threshold_bank_summary.csv',index=False,float_format='%.17g')
    print(pd.DataFrame(s).to_string(index=False),flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('--taus',nargs='+',type=int,default=list(TAUS));a=a.parse_args()
    for tau in a.taus:run(tau)
if __name__=='__main__':main()
