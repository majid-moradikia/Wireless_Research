"""Direct event diagnostic, independent of calibration draws and policy scoring.
Fixed diagnostic channels selected by deterministic link physics only.
"""
import sys,json,time,csv
from pathlib import Path
import numpy as np
from scipy.stats import beta
THIS=Path(__file__).resolve().parent
ROOT=THIS.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step2/kernel'))
from trajectory_kernel import TrajectoryPHY,generate_holds,STATE_TIMES_US,transition,project_noise,_packet_error,_white
N=1024; BATCH=64; P=.1; TAU=8000; SEED=309783014
PHASES=[1,2,3]
def main():
    t=time.monotonic()
    phy=TrajectoryPHY();rng=np.random.default_rng(SEED)
    coeff=np.array([phy.b*np.exp(1j*q*np.pi/2) for q in PHASES])
    quiet=np.flatnonzero(phy.jscale==0)
    coupled=int(np.argmax(phy.jscale))
    snr=10*np.log10(np.abs(phy.a+coeff)**2/phy.nscale**2)
    # Quiet channel nearest 12 dB nominal SNR (not selected using error data).
    near=np.array([quiet[np.argmin(abs(snr[i,quiet]-12))] for i in range(3)])
    seq=np.array([[[coupled]*4,[k]*4,[coupled,k,k,coupled]] for k in near])
    miss=np.ones((N,3,3),bool); labels=np.zeros((N,4),np.uint8)
    print('sequences',seq.tolist(),'quiet SNR',snr[np.arange(3),near],flush=True)
    for beg in range(0,N,BATCH):
        m=min(BATCH,N-beg);idx=slice(beg,beg+m)
        x=(rng.random(m)<P).astype(int); jumps=np.full((m,1),np.inf)
        for v in (0,1):
            j,_=generate_holds(int(np.sum(x==v)),v,P,TAU,3570.,rng) if np.any(x==v) else (np.empty((0,0)),None)
            if jumps.shape[1]<j.shape[1]:jumps=np.pad(jumps,((0,0),(0,j.shape[1]-jumps.shape[1])),constant_values=np.inf)
            jumps[x==v,:j.shape[1]]=j
        s0,sd,truth=phy.prepare_desired(rng.integers(0,2,(m,592),dtype=np.uint8))
        for s in range(4):
            tt=s*1000+STATE_TIMES_US
            mask=np.broadcast_to(x[:,None].astype(bool),(m,len(tt))).copy()
            for j in jumps.T:mask^=j[:,None]<=tt
            start=mask[:,0].astype(int);end=mask[:,-1].astype(int)
            dynamic=np.any((jumps>tt[0])&(jumps<=tt[-1]),axis=1)
            labels[idx,s]=np.where(dynamic,2+2*start+end,start)
            nt,_,ng=project_noise(_white(rng,mask.shape),_white(rng,mask.shape),mask,phy.h)
            nt*=phy.nscale
            for i in range(3):
                for k in np.unique(seq[i,:,s]):
                    errors=_packet_error(phy.a*s0+coeff[i,k]*sd,nt,ng,phy.jscale[k],truth)
                    for j in np.flatnonzero(seq[i,:,s]==k):miss[idx,i,j]&=errors
        if beg%256==0:print('events',beg+m,'elapsed',time.monotonic()-t,flush=True)
    np.savez_compressed(THIS/'direct_event.npz',miss=miss,labels=labels,sequences=seq,phases=PHASES,seed=SEED,n=N,tau_us=TAU,elapsed_s=time.monotonic()-t)
    print('done',miss.sum(0).tolist(),flush=True)
def compare():
    d=np.load(THIS/'direct_event.npz');q=np.load(ROOT/'trajectory_step3/calibration/Q_tau8000.npz')['Q'][1]
    miss=d['miss'];label=d['labels'];seq=d['sequences'];rows=[]
    # Crossed bootstrap: resample independent event draws and shared heldout
    # blocks; contrast actual event and conditional prediction on same labels.
    rng=np.random.default_rng(SEED+1); reps=5000
    bidx=rng.integers(0,q.shape[1],(reps,q.shape[1])); eidx=rng.integers(0,len(miss),(reps,len(miss)))
    for i,phase in enumerate(PHASES):
        for j,name in enumerate(['strong_coupling_repeated','quiet_near_12dB_repeated','mixed']):
            h=np.ones((q.shape[1],len(miss)))
            for s,k in enumerate(seq[i,j]):h*=q[i,:,s,k,:][:,label[:,s]]
            n=len(miss);cnt=int(miss[:,i,j].sum());alpha=.05/9
            lo=beta.ppf(alpha/2,cnt,n-cnt+1) if cnt else 0.
            hi=beta.ppf(1-alpha/2,cnt+1,n-cnt) if cnt<n else 1.
            # Compress identical path-label sequences for bootstrap efficiency.
            code=np.ravel_multi_index(label.T,(6,)*4)
            uniq,inv=np.unique(code,return_inverse=True)
            hh=h[:,np.unique(inv,return_index=True)[1]]
            dd=miss[:,i,j].astype(float)
            diff=[]
            for a,b in zip(bidx,eidx):
                w=np.bincount(inv[b],minlength=len(uniq))/n
                diff.append(dd[b].mean()-hh[a].mean(0)@w)
            dl,du=np.quantile(diff,[alpha/2,1-alpha/2])
            rows.append(dict(phase=phase,case=name,channels=';'.join(map(str,seq[i,j])),actual_misses=cnt,n=n,direct=cnt/n,direct_sim_lo=lo,direct_sim_hi=hi,coarsened_prediction=h.mean(),difference=cnt/n-h.mean(),crossed_sim_lo=dl,crossed_sim_hi=du,compatible=bool(dl<=0<=du)))
    with (THIS/'direct_event_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2))
if __name__=='__main__':
    if '--compare' in sys.argv:compare()
    else:main()
