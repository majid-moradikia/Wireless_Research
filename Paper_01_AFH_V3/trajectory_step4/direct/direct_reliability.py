"""Precommitted independent synthetic waveform event reliability experiment.
Target: stationary mean DATA miss risk over fixed Stage3 B5-R/8ms schedule's
21 links * 32 fixed start counters * 6000 positions. No claim for each window.
One fresh guarded 592-bit B/event. Full continuous CTMC, disjoint noise supports.
Exact conditional Gaussian sampling; early terminate only at a DATA success.
"""
import sys,json,hashlib,time,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import cholesky_banded
from scipy.signal import fftconvolve
from scipy.stats import beta,binom
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
sys.path.insert(0,str(ROOT/'trajectory_step2/kernel'))
from trajectory_kernel import TrajectoryPHY,STATE_TIMES_US,_packet_error,_white
from trajectory_phy import FS,B,SPS,HALF,L,MASK_SAMPLES,FIR_LENGTH,boundary_operator,project_noise
N=64000;BATCH=128; MASTER=612982201;P=.1;TAU=8000.;WINDOW=570.;HORIZON=3570.
ALPHA=.05;TARGET=1e-4;POL='B5-R';ARCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz'
NB=1+((FIR_LENGTH-1)//SPS)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rng(*ks):return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,ks)]))
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def prepare(phy):
    h=phy.h[::-1]
    # A[j,l]=sqrt(FS/B)*h[l-8j] for supported prefilter samples.
    # lower band entry R[j+d,j] stationary sum over common raw taps.
    r=np.array([np.dot(h[:len(h)-d*SPS],h[d*SPS:])*(FS/B) for d in range(NB)])
    ab=np.zeros((NB,L+1))
    for d in range(NB):ab[d,:L+1-d]=r[d]
    chol=cholesky_banded(ab,lower=True,check_finite=True)
    LL=np.zeros((L+1,L+1))
    for d in range(NB):LL[np.arange(d,L+1),np.arange(L+1-d)]=chol[d,:L+1-d]
    A=boundary_operator(phy.h)*np.sqrt(FS/B)
    expected=A@A.T
    err=np.max(abs(LL@LL.T-expected))
    rel=np.linalg.norm(LL@LL.T-expected,'fro')/np.linalg.norm(expected,'fro')
    eig=float(np.linalg.eigvalsh(expected).min())
    np.testing.assert_allclose(LL@LL.T,expected,rtol=1e-10,atol=2e-15)
    # Verify banded multiplication against explicit dense lower factor.
    rr=rng(999);z=_white(rr,(17,L+1));np.testing.assert_allclose(atom_draw(z,chol),z@LL.T,rtol=1e-12,atol=3e-15)
    # Dynamic noise exact when one combined raw unit Gaussian is multiplied
    # by sqrt(thermal + gated external variance). FFT uses same sample rows
    # as independent raw polyphase reference for the combined raw input.
    mask=rr.random((9,MASK_SAMPLES))>.63
    raw=_white(rr,mask.shape)*np.sqrt(phy.nscale**2+phy.jscale.max()**2*mask)
    fft=raw_project(raw,phy.h)
    poly=project_noise(raw,np.zeros_like(raw),mask,phy.h)[0]
    np.testing.assert_allclose(fft,poly,rtol=2e-12,atol=4e-15)
    checks=dict(atom_covariance_max_abs=float(err),atom_covariance_relative_fro=float(rel),minimum_covariance_eigen=eig,
                dynamic_combined_raw_fft_vs_polyphase_max_abs=float(np.max(np.abs(fft-poly))),atom_bandwidth=NB,
                direct_schedule_sha256=sha(ARCH))
    return chol,checks
def atom_draw(z,chol):
    out=z*chol[0]
    for d in range(1,NB):out[:,d:]+=z[:,:-d]*chol[d,:-d]
    return out
def raw_project(raw,h):
    ix=HALF+np.arange(L+1)*SPS
    return fftconvolve(raw,h[None,:],mode='same',axes=1)[:,ix]*np.sqrt(FS/B)
def paths(m,g):
    """Independent uniformization (not conditional-stratum generator).
    Candidate Poisson process rate .9/tau, accept 0->1 with 1/9, 1->0 with 1.
    """
    init=g.random(m)<P;state=init.copy()
    n=g.poisson(.9/TAU*HORIZON,m);J=int(n.max(initial=0))
    q=g.uniform(0,HORIZON,(m,J));q[np.arange(J)[None,:]>=n[:,None]]=np.inf
    q.sort(axis=1)
    acc=np.full(q.shape,np.inf)
    for i in range(J):
        take=np.isfinite(q[:,i])&(g.random(m)<np.where(state,1.,1/9))
        acc[take,i]=q[take,i];state^=take
    acc.sort(axis=1)
    for i in range(J-1):
        assert np.all(acc[:,i+1]>=acc[:,i])
    return init,acc
def st_at(init,jumps,t):
    return init^(np.count_nonzero(jumps<=t,axis=1)%2).astype(bool)
def task(b,phy,chol,seq,ph):
    i0=b*BATCH;i1=min(N,i0+BATCH);m=i1-i0
    g_bits=rng(2,b)
    bits=g_bits.integers(0,2,(m,592),dtype=np.uint8)
    init,jumps=paths(m,rng(3,b))
    s0,sd,truth=phy.prepare_desired(bits)
    local=seq[i0:i1];phase=ph[i0:i1]+1
    labels=np.zeros((m,4),np.uint8);miss=np.ones(m,bool)
    evals=np.zeros((m,4),bool);errors=np.zeros((m,4),bool)
    for s in range(4):
        start=s*1000.;finish=start+WINDOW
        X=st_at(init,jumps,start);Y=st_at(init,jumps,finish)
        num=np.count_nonzero((jumps>start)&(jumps<=finish),axis=1)
        labels[:,s]=np.where(num>0,2+2*X.astype(int)+Y.astype(int),X.astype(int))
        idx=np.flatnonzero(miss)
        if not len(idx):continue
        evals[idx,s]=True
        k=local[idx,s];tt=start+STATE_TIMES_US
        # Independent per-slot residual RNG; previous success/termination does
        # not influence the conditional law of later fresh noise.
        gr=rng(4,b,s);mask=np.broadcast_to(init[idx,None],(len(idx),len(tt))).copy()
        for z in jumps[idx].T:mask^=z[:,None]<=tt
        assert np.array_equal(mask[:,0],X[idx]);assert np.array_equal(mask[:,-1],Y[idx])
        jscale=phy.jscale[k]
        dyn=np.any(mask!=mask[:,0,None],axis=1)&(jscale>0)
        noise=np.empty((len(idx),L+1),np.complex128)
        atom=~dyn
        if atom.any():
            nn=_white(gr,(int(atom.sum()),L+1))
            scale=np.sqrt(phy.nscale**2+jscale[atom]**2*mask[atom,0])
            noise[atom]=atom_draw(nn,chol)*scale[:,None]
        if dyn.any():
            zz=_white(gr,(int(dyn.sum()),MASK_SAMPLES))
            v=np.sqrt(phy.nscale**2+jscale[dyn,None]**2*mask[dyn])
            noise[dyn]=raw_project(zz*v,phy.h)
        signal=phy.a*s0[idx]+phy.b[k,None]*np.exp(1j*phase[idx,None]*np.pi/2)*sd[idx]
        e=_packet_error(signal,noise,np.zeros_like(noise),0.,truth[idx])
        if b in (0,1,2): # check varying channel/phase vector reference detector
            ee=_packet_error(signal,noise,np.zeros_like(noise),0.,truth[idx],method='numpy')
            np.testing.assert_array_equal(e,ee)
        errors[idx,s]=e
        miss[idx]=e
    np.testing.assert_array_equal(evals.sum(1),np.where(miss,4,evals.sum(1)))
    np.testing.assert_array_equal(miss,errors.all(1))
    return i0,i1,miss,evals,errors,labels,init,jumps,np.packbits(bits,axis=1)
def select():
    arr=np.load(ARCH)
    assert np.array_equal(arr['policies'],np.array(C.POLICIES))
    policies=arr['active']; k=arr['policies'].tolist().index(POL)
    # exactly uniform index across schedule slots with replacement, independent
    # of all receiver noise, CTMC paths, training and held calibration.
    flat=rng(1).integers(0,7*3*32*6000,N,dtype=np.int64)
    u,ph,j,pos=np.unravel_index(flat,(7,3,32,6000))
    mp=policies[u,ph,k,j,pos];counter=(j*2048+pos)%65536
    seq=np.empty((N,4),np.uint8)
    for ii in range(7):
        plan=C.plan_for(ii+1,False);ix=np.flatnonzero(u==ii)
        seq[ix]=plan[mp[ix],counter[ix]]
        del plan
    assert seq.max()<37
    return flat,u,ph,j,pos,mp,counter,seq
def main():
    t=time.monotonic()
    # Manifest is written before any trial outcomes are sampled; if interrupted,
    # a rerun must use the exact same frozen sample size and seed.
    manifest=dict(scope='primary Stage3 B5-R/8ms schedule mean stationary synthetic DATA deadline miss probability, NOT per window or hardware',
        sample_size=N,one_sided_alpha=ALPHA,target_mean=TARGET,master_seed=MASTER,batch_size=BATCH,policy=POL,tau_us=TAU,p_busy=P,
        sample_with_replacement='uniform offered position from 7 fixed UIDs x3 fixed phase x32 fixed start x6000 events',
        schedule_sha256=sha(ARCH),source_sha256=sha(__file__),rng_keys='selection [MASTER,1], bits [MASTER,2,batch], CTMC [MASTER,3,batch], noise [MASTER,4,batch,slot]',
        stopping_rule='exactly 64000 trials, no optional stopping; stop attempt loop after first DATA success only',comparison='one frozen primary schedule, single 95% one-sided CP; no multiplicity issue',
        power_at_11ppm=float(binom.cdf(2,N,11e-6)),accept_max_misses=2)
    lock=HERE/'preregistered.json'
    if lock.exists():assert json.loads(lock.read_text())==manifest
    else:write(lock,manifest)
    print('PRESPECIFIED',json.dumps(manifest),flush=True)
    phy=TrajectoryPHY();chol,checks=prepare(phy);write(HERE/'noise_validation.json',checks)
    print('VALIDATED',checks,flush=True)
    flat,u,ph,j,pos,mp,counter,seq=select()
    saved=[];nwork=3
    # Use three worker threads: FFT/Gaussian linear algebra releases GIL; each
    # batch has independent seed namespaces and disjoint output.
    with ThreadPoolExecutor(max_workers=nwork) as ex:
        for r in ex.map(lambda b:task(b,phy,chol,seq,ph),range(math.ceil(N/BATCH))):
            saved.append(r)
            if len(saved)%50==0:print('batch complete',len(saved),'/',math.ceil(N/BATCH),'elapsed_s',round(time.monotonic()-t,1),flush=True)
    assert len(saved)==math.ceil(N/BATCH) and saved[-1][1]==N
    m0,attempts,errors,labels,init=(np.concatenate([a[i] for a in saved],axis=0) for i in range(2,7))
    width=max(a[7].shape[1] for a in saved)
    jumps=np.concatenate([np.pad(a[7],((0,0),(0,width-a[7].shape[1])),constant_values=np.inf) for a in saved])
    bits=np.concatenate([a[8] for a in saved])
    assert m0.shape==(N,) and errors.shape==(N,4) and attempts.shape==(N,4)
    X=int(m0.sum())
    upper=float(beta.ppf(1-ALPHA,X+1,N-X)) if X<N else 1.
    low=float(beta.ppf(.025,X,N-X+1)) if X else 0.
    hi=float(beta.ppf(.975,X+1,N-X)) if X<N else 1.
    np.savez_compressed(HERE/'direct_primary_trials.npz',flat=flat,uid=u,phase=ph,history=j,position=pos,map=mp,counter=counter,channels=seq,
        miss=m0,evaluated=attempts,error=errors,labels=labels,initial_on=init,continuous_jumps=jumps,guarded_bits_packed=bits,
        n=N,tau_us=TAU,p=P,master=MASTER,schedule_sha256=sha(ARCH))
    res=dict(n=N,misses=X,risk_ppm=X/N*1e6,upper95_one_sided_ppm=upper*1e6,two_sided95_ppm=[low*1e6,hi*1e6],
        mean_100ppm_gate_pass=bool(upper<=TARGET),evaluated_slots=attempts.sum(0).tolist(),
        initial_on_fraction=float(init.mean()),average_jump_count=float(np.isfinite(jumps).sum()/N),
        elapsed_s=time.monotonic()-t,trials_sha256=sha(HERE/'direct_primary_trials.npz'),preregister_manifest_sha256=sha(lock))
    write(HERE/'direct_primary_result.json',res);print('COMPLETE',json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
