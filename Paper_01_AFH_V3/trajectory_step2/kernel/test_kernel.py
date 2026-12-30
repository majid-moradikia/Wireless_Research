"""Step 2 component invariants and actual shifted-path waveform regression."""
import json,time
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from trajectory_kernel import (TrajectoryPHY,KernelReceiver,conditional_paths,transition,stratum_weights,
    assemble_kernel,cp,generate_holds,STATE_TIMES_US,DELTA_US,SUPPORT_US,
    MASK_SAMPLES,modem,L,SPS,HALF,FS,_white)
from trajectory_phy import B
from run_kernel import BANK,FIXED_CH,COMPONENTS
HERE=Path(__file__).resolve().parent
P=.1;TAUS=(250,2000,8000);SEED=419537
rng=np.random.default_rng(SEED)
def main():
    t0=time.monotonic();rx=TrajectoryPHY();fixed=KernelReceiver(rx,BANK);iid=KernelReceiver(rx)
    active=rx.jscale>0
    # Exact mixture validation and support endpoint/tail decomposition.
    for tau in TAUS:
        p=transition(DELTA_US,P,tau)
        for x in (0,1):
            w=stratum_weights(x,P,tau)
            np.testing.assert_allclose(w@transition(DELTA_US-SUPPORT_US,P,tau)[[x,0,1],:],p[x],rtol=3e-14,atol=3e-15)
        # Algebra exact q=0/1 including zero-coupling structural simplification.
        for nerr in (0,20):
            z=assemble_kernel(np.full((1,37,2),nerr),20,np.full((1,37,2,2),nerr),20,
                              np.arange(37),active,P,tau,COMPONENTS)
            np.testing.assert_allclose(z['F'][0],np.broadcast_to(p*(nerr/20),(37,2,2)),rtol=3e-14,atol=3e-15)
    masks=[];path_stats=[]
    for tau in TAUS:
        for x in (0,1):
            for s in (0,1):
                pp=conditional_paths(4,x,s,P,tau,rng)
                m=pp.states()
                assert np.all(m[:,0]==x) and np.all(m[:,-1]==s)
                assert np.all(pp.jump_counts>=1)
                assert all(np.all(np.diff(row[np.isfinite(row)])>0) for row in pp.jumps)
                masks.append(m)
                path_stats.append([tau,x,s,pp.proposed,int(pp.jump_counts.max())])
    masks=np.concatenate([np.zeros((2,MASK_SAMPLES),bool),np.ones((2,MASK_SAMPLES),bool),*masks])
    n=len(masks);ch=FIXED_CH
    zt=_white(rng,masks.shape);ze=_white(rng,masks.shape)
    bits=rng.integers(0,2,(n,L+2*modem.GUARD),dtype=np.uint8)
    # Fast gated-only exact same draws as Step1 reference, not inferred from
    # same Monte Carlo summaries.
    v=fixed.given_draws(masks,ch,zt,ze);q=iid.given_draws(masks,ch,zt,ze,bits)
    for b,bd in enumerate(BANK):
        ref=rx.evaluate_given_draws(masks,ch,bd,zt,ze,projection='fft',detector='phase')
        np.testing.assert_array_equal(v[b],ref['gated'])
    ref=rx.evaluate_given_draws(masks,ch,bits,zt,ze,projection='fft',detector='phase')
    np.testing.assert_array_equal(q[0],ref['gated'])
    count=(len(BANK)+1)*n*len(ch)
    # Direct combined whole waveform replay at selected genuine shifted paths
    # and two endpoints; receiver guard aligns to input raw noise support.
    inds=[0,2,6,14,22,38,50]
    m=masks[inds];tt=zt[inds];ee=ze[inds]
    max_boundary_error=0;count_full=0
    for b,bd in enumerate(BANK):
        bd=np.tile(bd,(len(m),1))
        tmp=rx.evaluate_given_draws(m,ch,bd,tt,ee,return_trace=True)
        tr=tmp['trace']
        tx,_=modem.transmit(bd)
        txd=fftconvolve(tx,rx.delay_taps[None,:],mode='same',axes=1)
        offset=modem.GUARD*SPS-HALF
        th=np.zeros_like(tx);eg=np.zeros_like(tx)
        th[:,offset:offset+MASK_SAMPLES]=tt*np.sqrt(FS/B)
        eg[:,offset:offset+MASK_SAMPLES]=ee*m*np.sqrt(FS/B)
        for j,k in enumerate(ch):
            raw=rx.a*tx+rx.b[k]*txd+th*rx.nscale+eg*rx.jscale[k]
            y=modem.boundary_samples(modem.filt(raw,rx.h),L)
            expected=rx.a*tr['direct_boundary']+rx.b[k]*tr['delayed_boundary']+tr['thermal_scaled_boundary']+tr['gated_external_unit_boundary']*rx.jscale[k]
            max_boundary_error=max(max_boundary_error,float(np.max(abs(y-expected))))
            np.testing.assert_allclose(y,expected,rtol=3e-13,atol=3e-13)
            err=(modem.detect(y)!=tr['truth']).any(axis=1)
            np.testing.assert_array_equal(err,v[b,inds,j]);count_full+=len(err)
    # Explicit atom pairing parity across all fixed blocks and channels.
    off=np.zeros_like(masks)
    pair=fixed.given_draws(off,ch,zt,ze,pair_endpoints=True)
    for x in (0,1):
        actual=fixed.given_draws(np.full_like(off,x),ch,zt,ze)
        np.testing.assert_array_equal(actual,pair[...,x])
    report=dict(test_seed=SEED,passed=True,conditional_paths=n-4,constant_paths=4,
      fixed_block_count=len(BANK),channels=ch.tolist(),fast_vs_step1_full_fft_decisions=int(count),
      independent_combined_whole_waveform_decisions=int(count_full),max_combined_boundary_error=max_boundary_error,
      analytic_weight_identity_all_q0_q1='PASS',pair_atom='PASS',conditional_path_stats=path_stats,
      runtime_s=time.monotonic()-t0)
    (HERE/'kernel_test_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
