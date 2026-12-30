"""Independent direct full-substep joint failure / ending state validation.

Samples full [0,1000] continuous CTMC paths, then rasterizes exactly only the
receiver support [0,570], jointly measures error & shifted endpoint. Does not
use no-jump weights, conditional strata, or tail analytic transition in direct
estimates. Independent of run_kernel.py RNG streams.
"""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
from trajectory_kernel import (HERE,KernelReceiver,TrajectoryPHY,generate_holds,
    STATE_TIMES_US,DELTA_US,cp,transition)
P=.1;TAUS=np.array([250.,2000.,8000.])
CH=np.array([1,3,5,8,14,29])
SEED=917552

def generate(n,batch):
    t0=time.monotonic();rec=KernelReceiver(TrajectoryPHY())
    counts=np.zeros((len(TAUS),len(CH),2,2),int)
    end_counts=np.zeros((len(TAUS),2,2),int)
    direct=HERE/'direct_groups';direct.mkdir(exist_ok=True)
    for i,tau in enumerate(TAUS):
        for x in (0,1):
            j,s=generate_holds(n,x,P,tau,DELTA_US,
                    np.random.default_rng(np.random.SeedSequence([SEED,int(tau),x,1])))
            masks=np.full((n,len(STATE_TIMES_US)),x,bool)
            for ji in j.T:masks^=ji[:,None]<=STATE_TIMES_US[None,:]
            errors=rec.simulate(masks,CH,
                    np.random.default_rng(np.random.SeedSequence([SEED,int(tau),x,2])),
                    batch)[0]
            for y in (0,1):
                counts[i,:,x,y]=errors[s==y].sum(0)
                end_counts[i,x,y]=int((s==y).sum())
            np.savez_compressed(direct/f'direct_tau{int(tau)}_x{x}.npz',jumps=j,
                    end_states=s,errors=errors,channels=CH,p=P,tau_us=tau,start=x,
                    seed_path=[SEED,int(tau),x,1],seed_receiver=[SEED,int(tau),x,2])
            print('DIRECT tau',tau,'x',x,'N',n,'end',end_counts[i,x].tolist(),
                  'elapsed s',time.monotonic()-t0,flush=True)
    np.savez_compressed(HERE/'direct_joint_counts.npz',counts=counts,n=n,channels=CH,
                       tau_us=TAUS,end_counts=end_counts,seed=SEED,
                       elapsed_s=time.monotonic()-t0)
def compare():
    z=np.load(HERE/'direct_joint_counts.npz');n=int(z['n']);counts=z['counts'];ends=z['end_counts']
    rows=[];endrows=[]
    for i,tau in enumerate(TAUS):
        fit=np.load(HERE/f'iid_tau{int(tau)}.npz')
        for x in (0,1):
            for y in (0,1):
                ee=int(ends[i,x,y]);lo,hi=cp(ee,n,.05/12)
                pp=transition(DELTA_US,P,tau)[x,y]
                endrows.append(dict(tau_us=tau,start=x,end=y,count=ee,n=n,
                                    empirical=ee/n,analytic=pp,sim95_lo=lo,sim95_hi=hi,
                                    covered=bool(lo<=pp<=hi)))
                for c,k in enumerate(CH):
                    e=int(counts[i,c,x,y]);q=e/n;k=int(k)
                    lo,hi=cp(e,n,.05)
                    slo,shi=cp(e,n,.05/counts.size)
                    f=float(fit['F'][0,k,x,y])
                    fl=float(fit['F_lo'][0,k,x,y]);fh=float(fit['F_hi'][0,k,x,y])
                    fsl=float(fit['F_sim_lo'][0,k,x,y]);fsh=float(fit['F_sim_hi'][0,k,x,y])
                    rows.append(dict(tau_us=tau,channel=k,start=x,end=y,
                        direct_error_and_end=e,n=n,direct_joint=q,direct95_lo=lo,direct95_hi=hi,
                        direct_sim95_lo=slo,direct_sim95_hi=shi,F=f,F_row95_lo=fl,F_row95_hi=fh,
                        F_sim95_lo=fsl,F_sim95_hi=fsh,difference=q-f,
                        row_interval_overlap=bool(max(lo,fl)<=min(hi,fh)),
                        simultaneous_interval_overlap=bool(max(slo,fsl)<=min(shi,fsh))))
    for file,rr in [('direct_joint_validation.csv',rows),('direct_end_validation.csv',endrows)]:
        with (HERE/file).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    maxerr=max(rows,key=lambda r:abs(r['difference']))
    summary=dict(n_per_start_tau=n,independent_direct_trials=n*len(TAUS)*2,
        channels=CH.tolist(),seed=SEED,validation_joint_cells=len(rows),
        row_overlap_count=sum(r['row_interval_overlap'] for r in rows),
        simultaneous_overlap_count=sum(r['simultaneous_interval_overlap'] for r in rows),
        endpoint_analytic_coverage=sum(r['covered'] for r in endrows),endpoint_cells=len(endrows),
        rmse=float(np.sqrt(np.mean([r['difference']**2 for r in rows]))),
        max_absolute_difference=abs(maxerr['difference']),worst_cell=maxerr,
        elapsed_s=float(z['elapsed_s']),
        caution='Direct family 95% and kernel family 95% are separately simultaneous; intersection has at least 90% joint coverage by union bound, not a 95% equality test. Compatible intervals do not prove identical simulated probabilities.')
    (HERE/'direct_validation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=1024)
    ap.add_argument('--batch',type=int,default=64);ap.add_argument('--compare-only',action='store_true')
    ap.add_argument('--generate-only',action='store_true')
    args=ap.parse_args()
    if not args.compare_only:generate(args.n,args.batch)
    if not args.generate_only:compare()
