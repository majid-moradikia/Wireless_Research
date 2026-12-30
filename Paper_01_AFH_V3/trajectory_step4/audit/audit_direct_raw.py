"""Independent end-to-end audit of frozen Stage4 rare reliability raw artifact.

Rebuild all discrete selections and continuous paths from preregistered seeds;
replay independent dense-atom/polyphase-dynamic receiver for prescribed batches
and any batches containing direct misses (diagnostic only, no tuning).
"""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
from scipy.stats import beta, binom, poisson
from scipy.linalg import cholesky

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
DIRECT=D.parent/'direct'
ARCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz'
# Independent scalar channel selection path, not any production direct function.
sys.path.insert(0,str(ROOT/'review_gate/simulation/Paper_01_AFH/src'))
from afh.channel_selection import csa2_channels
from afh.optimization import BANK
sys.path.insert(0,str(ROOT/'trajectory_step1/waveform'))
from trajectory_phy import (TrajectoryPHY,FS,B,SPS,FIR_LENGTH,BOUNDARIES,
                            MASK_SAMPLES,project_noise,modem)
PLAN=json.loads((ROOT/'review_gate/simulation/Paper_01_AFH/scripts/stage23/protocol23.json').read_text())
TIMES=np.arange(MASK_SAMPLES,dtype=float)*1e6/FS
SEED=612982201
N=64000; STEP=128; TAU=8000.; HORIZON=3570.; P=.1

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def gen(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED,*map(int,keys)]))

def white(rg,shape):
    return (rg.normal(size=shape)+1j*rg.normal(size=shape))/np.sqrt(2)

def reconstruct_paths(b,m):
    """Independent scalar accepted-event walk using allocated candidate marks."""
    rg=gen(3,b)
    start=rg.random(m)<P
    total=rg.poisson(.9/TAU*HORIZON,m)
    maxn=int(total.max(initial=0))
    candidates=rg.uniform(0,HORIZON,(m,maxn))
    marks=np.array([rg.random(m) for _ in range(maxn)]).T
    # Each row uses first n candidate uniforms, ordered within row. Unused marks
    # are still consumed in the identical fixed RNG namespace.
    ans=[]
    for i in range(m):
        xs=sorted(candidates[i,:total[i]].tolist())
        state=bool(start[i]); actual=[]
        for time,mark in zip(xs,marks[i]):
            if mark < (1 if state else 1/9):
                actual.append(time);state=not state
        ans.append(np.array(actual,float))
    return start,ans, total

def verify_inputs(q,pre):
    assert pre['sample_size']==N and pre['master_seed']==SEED
    assert pre['batch_size']==STEP and pre['tau_us']==TAU and pre['p_busy']==P
    assert pre['policy']=='B5-R' and pre['schedule_sha256']==sha(ARCH)
    assert pre['source_sha256']==sha(DIRECT/'direct_reliability.py')
    flat=np.asarray(q['flat'])
    np.testing.assert_array_equal(flat,gen(1).integers(0,7*3*32*6000,N,dtype=np.int64))
    # independent integer decomposition of C-order index
    pos=flat%6000; a=flat//6000; hist=a%32; a//=32; phase=a%3; uid=a//3
    for name,arr in [('uid',uid),('phase',phase),('history',hist),('position',pos)]:
        np.testing.assert_array_equal(q[name],arr)
    with np.load(ARCH,allow_pickle=False) as arch:
        pol=arch['policies'].tolist().index('B5-R')
        mp=arch['active'][uid,phase,pol,hist,pos]
        np.testing.assert_array_equal(q['map'],mp)
    counters=(hist*2048+pos)%65536
    np.testing.assert_array_equal(q['counter'],counters)
    for i,(u,c,m) in enumerate(zip(uid,counters,mp)):
        hops=csa2_channels(int(PLAN['test_aa_hex'][int(u)+1],16),int(c),BANK[int(m)],4)
        np.testing.assert_array_equal(q['channels'][i],hops)
    np.testing.assert_array_equal(q['guarded_bits_packed'].shape,[N,74])
    n_candidates=0
    for b in range((N+STEP-1)//STEP):
        lo=b*STEP;hi=min(lo+STEP,N);m=hi-lo
        expected_bits=np.packbits(gen(2,b).integers(0,2,(m,592),dtype=np.uint8),axis=1)
        np.testing.assert_array_equal(q['guarded_bits_packed'][lo:hi],expected_bits)
        start,actual,total=reconstruct_paths(b,m)
        n_candidates+=int(total.sum())
        np.testing.assert_array_equal(q['initial_on'][lo:hi],start)
        for i,jumps in enumerate(actual):
            saved=q['continuous_jumps'][lo+i]
            actual_n=np.count_nonzero(np.isfinite(saved))
            np.testing.assert_array_equal(saved[:actual_n],jumps)
            assert np.all(np.isinf(saved[actual_n:]))
    jumps=q['continuous_jumps'];init=q['initial_on']
    assert np.all((jumps>0)&(jumps<=HORIZON)|np.isinf(jumps))
    assert np.all(jumps[:,1:]>=jumps[:,:-1])
    assert np.all(np.where(np.isfinite(jumps[:,1:]),jumps[:,1:]>jumps[:,:-1],True))
    lab=np.empty((N,4),np.uint8)
    endpoints=[]
    for s in range(4):
        # independently compute interval membership and start/end parity
        start=s*1000.;end=start+570.
        a=(jumps<=start).sum(1);b=(jumps<=end).sum(1)
        x=(init.astype(int)+a)%2;y=(init.astype(int)+b)%2
        lab[:,s]=np.where(b>a,2+2*x+y,x)
        endpoints.extend([x,y])
    np.testing.assert_array_equal(lab,q['labels'])
    endpoints=np.column_stack(endpoints)
    assert endpoints.shape==(N,8)
    marg=np.mean(endpoints,axis=0)
    z=(marg-P)/np.sqrt(P*(1-P)/N)
    # Broad stationary diagnostics, not hypothesis testing after selection.
    assert abs(z).max()<5.0
    endpoint_t=np.ravel(np.column_stack([np.arange(4)*1000.,np.arange(4)*1000.+570.]))
    rows=[]
    for s in range(7):
        dt=endpoint_t[s+1]-endpoint_t[s]
        for a in range(2):
            use=endpoints[:,s]==a;n=int(use.sum())
            est=endpoints[use,s+1].mean()
            expect=P+(a-P)*np.exp(-dt/TAU)
            zz=(est-expect)/np.sqrt(expect*(1-expect)/n)
            rows.append(dict(endpoint_pair=s,start_state=a,num_trials=n,dt_us=dt,
                             est=est,expect=expect,standardized_diagnostic=zz))
    assert max(abs(r['standardized_diagnostic']) for r in rows)<5
    # Validate attempt/error status for all offered trials, not only sampled rows.
    miss=q['miss'];ev=q['evaluated'];err=q['error']
    tries=ev.sum(1)
    assert np.all((tries>=1)&(tries<=4))
    np.testing.assert_array_equal(ev,np.arange(4)[None,:]<tries[:,None])
    np.testing.assert_array_equal(err,np.arange(4)[None,:]<np.where(miss,4,tries-1)[:,None])
    np.testing.assert_array_equal(miss,err.all(1))
    np.testing.assert_array_equal(ev[:,0],np.ones(N,bool))
    assert np.all(tries[miss]==4)
    return dict(positions_reconstructed=N,scalar_hop_tuples_reconstructed=N,
                path_and_packed_bit_seed_reconstructed=N,
                coarse_support_strata_reconstructed=int(lab.size),
                endpoint_marginal_max_std=float(abs(z).max()),
                max_transition_std_diagnostic=max(abs(r['standardized_diagnostic']) for r in rows),
                endpoint_marginal_on=marg.tolist(),total_accepted_jumps=int(np.isfinite(jumps).sum()),
                total_uniformization_candidates=n_candidates,transition_rows=rows,
                all_attempt_outcomes_logically_valid=True,
                attempt_counts=ev.sum(0).tolist())

def replay_batches(q):
    """Dense independent Cholesky, combined raw reference projection, decoder."""
    rx=TrajectoryPHY()
    # Compute dense boundary covariance from explicit overlapping tap sums.
    H=np.zeros((BOUNDARIES,MASK_SAMPLES))
    for i in range(BOUNDARIES):
        H[i,i*SPS:i*SPS+FIR_LENGTH]=rx.h[::-1]
    C=(FS/B)*(H@H.T);L=cholesky(C,lower=True)
    b0=[0,1,2,17,199,257,399,499]
    miss_batches=np.unique(np.flatnonzero(q['miss'])//STEP)
    chosen=sorted(set(b0).union(int(x) for x in miss_batches))
    n_eval=0;n_atoms=0;n_dyn=0
    for b in chosen:
        lo=STEP*b;hi=min(lo+STEP,N);m=hi-lo
        bits=np.unpackbits(q['guarded_bits_packed'][lo:hi],axis=1)
        start=q['initial_on'][lo:hi]
        jumps=q['continuous_jumps'][lo:hi]
        # Frozen original waveform modulation/channel coefficients, not production
        # direct helper. Independent dense atom covariance + FFT-independent
        # polyphase raw projection, and ordinary numpy differential detector.
        s0,sd,truth=rx.prepare_desired(bits)
        still=np.ones(m,bool)
        for s in range(4):
            ii=np.flatnonzero(still); n=len(ii)
            np.testing.assert_array_equal(q['evaluated'][lo:hi,s],still)
            if not n:continue
            n_eval+=n
            t=TIMES+1000*s
            jj=jumps[ii]
            state=(start[ii,None].astype(int)+np.sum(jj[:,:,None]<=t[None,None,:],axis=1))%2
            state=state.astype(np.uint8)
            ch=q['channels'][lo:hi,s][ii];phase=q['phase'][lo:hi][ii]+1
            amp=rx.jscale[ch]
            dynamic=np.any(state!=state[:,0,None],axis=1)&(amp>0)
            atom=~dynamic
            gauss=gen(4,b,s)
            z=np.empty((n,BOUNDARIES),complex)
            if atom.any():
                n_atoms+=int(atom.sum())
                g=white(gauss,(int(atom.sum()),BOUNDARIES))
                scale=np.sqrt(rx.nscale**2 + amp[atom]**2*state[atom,0])
                z[atom]=(g@L.T)*scale[:,None]
            if dynamic.any():
                n_dyn+=int(dynamic.sum())
                g=white(gauss,(int(dynamic.sum()),MASK_SAMPLES))
                sig=np.sqrt(rx.nscale**2+amp[dynamic,None]**2*state[dynamic])
                raw=sig*g
                # Existing raw polyphase projection, not production shortcut's FFT.
                z[dynamic]=project_noise(raw,np.zeros_like(raw),state[dynamic],rx.h,method='polyphase')[0]
            signal=rx.a*s0[ii]+(rx.b[ch]*np.exp(1j*phase*np.pi/2))[:,None]*sd[ii]
            e=(modem.detect(signal+z)!=truth[ii]).any(1)
            np.testing.assert_array_equal(e,q['error'][lo:hi,s][ii])
            still[ii]=e
        np.testing.assert_array_equal(still,q['miss'][lo:hi])
    return dict(prespecified_batches=b0,all_miss_batches=miss_batches.tolist(),
                full_batches_replayed=chosen,n_offered_positions_replayed=len(chosen)*STEP,
                exact_attempt_decision_parity=n_eval,atom_attempts=n_atoms,dynamic_attempts=n_dyn)

def main():
    t=time.monotonic()
    path=DIRECT/'direct_primary_trials.npz'
    pre=json.loads((DIRECT/'preregistered.json').read_text())
    res=json.loads((DIRECT/'direct_primary_result.json').read_text())
    q=np.load(path,allow_pickle=False)
    # Materialize arrays one time. Repeated NpzFile member access would decompress
    # the full array per scalar audit row.
    raw={k:q[k] for k in q.files}
    info=verify_inputs(raw,pre)
    print('All raw input and path reconstruction PASS',flush=True)
    neural=replay_batches(raw)
    print('Independent waveform decisions PASS',flush=True)
    m=int(np.sum(raw['miss']))
    u=float(beta.ppf(.95,m+1,N-m)) if m<N else 1.
    l=float(beta.ppf(.025,m,N-m+1)) if m else 0.
    hi=float(beta.ppf(.975,m+1,N-m)) if m<N else 1.
    assert res['n']==N and res['misses']==m
    assert abs(res['upper95_one_sided_ppm']-u*1e6)<1e-12
    assert abs(res['risk_ppm']-m/N*1e6)<1e-12
    np.testing.assert_allclose(res['two_sided95_ppm'],np.array([l,hi])*1e6,rtol=1e-12)
    assert res['mean_100ppm_gate_pass']==(u<=1e-4)
    assert res['trials_sha256']==sha(path)
    assert res['preregister_manifest_sha256']==sha(DIRECT/'preregistered.json')
    out=dict(disposition='PASS (fixed synthetic stationary mean only)',
             source_sha256=sha(DIRECT/'direct_reliability.py'),
             input_audit=info,waveform_subset_audit=neural,n=N,misses=m,
             risk_ppm=m/N*1e6,upper95_mean_ppm=u*1e6,
             exact_one_sided_test_p=float(binom.cdf(m,N,1e-4)),
             mean_gate_pass=bool(u<=1e-4),elapsed_s=time.monotonic()-t)
    (D/'audit_direct_raw_result.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
