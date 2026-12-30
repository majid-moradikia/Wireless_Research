"""Independent full-waveform parity and input-domain tests for Step 1 PHY.
Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u ...
Generate right-continuous exponential actual paths with guard history,
conditioned on X(0) via reversibility. Tests do not replace CTMC production
trajectory sampling. Only synthetic waveform parity and conditional noise.
"""
from pathlib import Path
import csv,json,time
import numpy as np
from scipy.signal import fftconvolve
from trajectory_phy import (TrajectoryPHY,modem,FS,B,SPS,HALF,L,BOUNDARIES,VARIANTS,
    MASK_SAMPLES,MASK_TIMES_US,PAYLOAD_SAMPLES,project_noise,boundary_operator,_get_lib)
HERE=Path(__file__).resolve().parent
SEED=614291
rng=np.random.default_rng(SEED)
T=560.
def actual_path(tau,x0,rng,p=.1):
    """Independent stationary reversible CTMC path conditioned on state at 0."""
    wait=lambda x: rng.exponential(tau/(p if x==0 else 1-p))
    x=x0;t=0.;back=[]
    while True:
        t-=wait(x)
        if t<-5.: break
        back.append(t);x=1-x
    xstart=x
    x=x0;t=0.;forward=[]
    while True:
        t+=wait(x)
        if t>1000.:break
        forward.append(t);x=1-x
    jumps=np.array(sorted(back+forward),float)
    mk=(xstart+np.searchsorted(jumps,MASK_TIMES_US,side='right'))%2
    x0r=(xstart+np.searchsorted(jumps,0.,side='right'))%2
    assert x0==x0r
    edges=np.r_[0.,jumps[(jumps>0.)&(jumps<T)],T]
    states=(xstart+np.searchsorted(jumps,edges[:-1],side='right'))%2
    occ=float(np.dot(np.diff(edges),states)/T)
    end=(xstart+len(jumps))%2
    nsignal=int(((jumps>0)&(jumps<T)).sum())
    assert abs(mk[HALF:HALF+PAYLOAD_SAMPLES].mean()-occ)<=nsignal*(1e6/FS)/T+1e-12
    return mk.astype(np.uint8),occ,end,jumps,xstart,nsignal

def raw_pair(n):
    def w():return (rng.normal(size=(n,MASK_SAMPLES))+1j*rng.normal(size=(n,MASK_SAMPLES)))/np.sqrt(2)
    return w(),w()

def main():
    t0=time.time()
    rx=TrajectoryPHY(); h=rx.h
    assert rx.config['ble']['data_bits']==560
    masks=[];occup=[]; rows=[]; jumps_all=[]
    for tau in (250.,2000.,8000.):
        for x0 in (0,1):
            for i in range(64):
                mask,occ,end,jumps,xstart,nj=actual_path(tau,x0,rng)
                masks.append(mask);occup.append(occ);jumps_all.append(jumps)
                rows.append([len(masks)-1,tau,x0,end,xstart,nj,len(jumps),occ,mask[HALF:HALF+PAYLOAD_SAMPLES].mean()])
    masks=np.array(masks,np.uint8); occup=np.array(occup,float)
    path_count=len(masks)
    assert path_count==384
    assert max(r[5] for r in rows)>=2
    # Explicit cases exercise both FIR boundary supports and sampled jumps
    # exactly on input grid (right-continuous convention).
    det=[]; doc=[]
    for label,start,stop in [('all_off',None,None),('all_on',-5.,565.125),
          ('past_guard_only',-5.,0.),('future_guard_only',560.,565.125),
          ('single_interior',137.125,251.5),('front_to_middle',-5.,85.5)]:
        m=np.zeros(MASK_SAMPLES,np.uint8)
        if start is not None: m[(MASK_TIMES_US>=start)&(MASK_TIMES_US<stop)]=1
        det.append(m); doc.append(label)
    mm=np.r_[masks,np.array(det)]
    oo=np.r_[occup,np.array(det)[:,HALF:HALF+PAYLOAD_SAMPLES].mean(axis=1)]
    bits=rng.integers(0,2,(len(mm),L+2*modem.GUARD),dtype=np.uint8)
    chans=np.array([0,1,3,5,8,10,14,28,29,36],int)
    zt,ze=raw_pair(len(mm))
    # All actual trajectories: paired noise projection and all packet
    # decisions versus independent FFT projection and original phase detector.
    max_proj_diff=0.;max_des_diff=0.; max_np_diff=0.;max_ret_diff=0.
    t_fast=0.;t_fft=0.;t_np=0.; n_dec=0
    for i in range(0,len(mm),32):
        sl=slice(i,min(i+32,len(mm)))
        args=(mm[sl],chans,bits[sl],zt[sl],ze[sl],oo[sl])
        t=time.time(); a=rx.evaluate_given_draws(*args,return_trace=True);t_fast+=time.time()-t
        t=time.time(); b=rx.evaluate_given_draws(*args,projection='fft',detector='phase',return_trace=True);t_fft+=time.time()-t
        for v in VARIANTS:
            np.testing.assert_array_equal(a[v],b[v]); n_dec+=a[v].size
        for key in ('thermal_unit_boundary','full_external_unit_boundary','gated_external_unit_boundary'):
            delta=np.max(np.abs(a['trace'][key]-b['trace'][key]))
            max_proj_diff=max(max_proj_diff,float(delta))
            np.testing.assert_allclose(a['trace'][key],b['trace'][key],atol=3e-13,rtol=3e-13)
        if i==0:
            # Independent NumPy exact FIR row implementation.
            t=time.time(); c=rx.evaluate_given_draws(*args,projection='numpy',detector='phase',return_trace=True);t_np=time.time()-t
            for key in ('thermal_unit_boundary','full_external_unit_boundary','gated_external_unit_boundary'):
                max_np_diff=max(max_np_diff,float(np.max(np.abs(a['trace'][key]-c['trace'][key]))))
                np.testing.assert_allclose(a['trace'][key],c['trace'][key],atol=3e-13,rtol=3e-13)
            for v in VARIANTS: np.testing.assert_array_equal(a[v],c[v])
        # Also compare support-convolution energy weights against direct FIR
        # variance integration at every RF sample in the payload.
        wconv=np.array([np.convolve(row,h*h,mode='same')[HALF:HALF+PAYLOAD_SAMPLES].mean()*(FS/B) for row in mm[sl]])
        np.testing.assert_allclose(wconv,a['admitted_fraction'],atol=5e-14,rtol=5e-14)
    print('PASS all actual + deterministic masks:',len(mm),'paired variant decisions',n_dec,'max noise-boundary delta',max_proj_diff,flush=True)
    # Full RX waveform parity, rather than just matching projections: select
    # actual paths at each tau/start (several per group, guarantee multi-jump)
    # and all deterministic masks. Build complete guarded complex waveform,
    # add raw thermal and gated external interference, convolve once.
    inds=[384+q for q in range(6)]
    for ii in range(6):
        rr=np.arange(ii*64,(ii+1)*64)
        # Max-jump and a distinct stationary-ish case.
        ix=max(rr,key=lambda q:rows[q][5])
        inds += [int(rr[0]),int(ix)] if ix!=rr[0] else [int(rr[0]),int(rr[1])]
    inds=np.unique(inds)
    m=mm[inds];u=oo[inds];bd=bits[inds];ztf=zt[inds];zef=ze[inds]
    oo_fast=rx.evaluate_given_draws(m,chans,bd,ztf,zef,u,return_trace=True)
    tr=oo_fast['trace']
    tx,_=modem.transmit(bd)
    txd=fftconvolve(tx,rx.delay_taps[None,:],mode='same',axes=1)
    # Filter delayed TX explicitly and compare independent order of convolution.
    bdelay=modem.boundary_samples(modem.filt(txd,h),L)
    max_des_diff=float(np.max(abs(bdelay-tr['delayed_boundary'])))
    np.testing.assert_allclose(bdelay,tr['delayed_boundary'],atol=3e-13,rtol=3e-13)
    start=modem.GUARD*SPS-HALF
    full_zth=np.zeros_like(tx);full_zef=np.zeros_like(tx);full_zeg=np.zeros_like(tx)
    full_zth[:,start:start+MASK_SAMPLES]=ztf*np.sqrt(FS/B)
    full_zef[:,start:start+MASK_SAMPLES]=zef*np.sqrt(FS/B)
    full_zeg[:,start:start+MASK_SAMPLES]=zef*m*np.sqrt(FS/B)
    full_count=0
    for j,k in enumerate(chans):
        mp=rx.a*tx+rx.b[k]*txd
        sc=rx.center_gain[k]*tx
        sig_mp=rx.a*tr['direct_boundary']+rx.b[k]*tr['delayed_boundary']
        sig_sc=rx.center_gain[k]*tr['direct_boundary']
        for var in VARIANTS:
            if var=='gated':
                z=full_zeg; nse=tr['gated_external_unit_boundary'];amp=np.full(len(m),rx.jscale[k])
            else:
                z=full_zef;nse=tr['full_external_unit_boundary']
                frac=oo_fast['admitted_fraction'] if var=='energy_matched_average' else u
                amp=rx.jscale[k]*np.sqrt(frac)
            desired=sc if var=='scalar_average' else mp
            rec=desired+full_zth*rx.nscale+z*amp[:,None]
            actual=modem.boundary_samples(modem.filt(rec,h),L)
            desired_bound=sig_sc if var=='scalar_average' else sig_mp
            expected=desired_bound+tr['thermal_scaled_boundary']+nse*amp[:,None]
            max_ret_diff=max(max_ret_diff,float(np.max(abs(actual-expected))))
            np.testing.assert_allclose(actual,expected,atol=3e-13,rtol=3e-13)
            dec=(modem.detect(actual)!=tr['truth']).any(axis=1)
            np.testing.assert_array_equal(dec,oo_fast[var][:,j])
            full_count+=len(dec)
    print('PASS independent combined full waveform:',len(m),'paths',full_count,'packet decisions; max boundary discrepancy',max_ret_diff,flush=True)
    # Explicit OFF, ON and support impulse. Last prefilter sample cannot
    # affect interior mean power, but must contribute to final boundary.
    g0=np.zeros((1,MASK_SAMPLES),np.uint8);g1=np.ones_like(g0)
    thermal=np.zeros((1,MASK_SAMPLES),complex);external=thermal.copy()
    external[0,0]=1.;external[0,-1]=2j
    _,full,off=project_noise(thermal,external,g0,h)
    _,full2,on=project_noise(thermal,external,g1,h)
    np.testing.assert_array_equal(off,np.zeros_like(off))
    np.testing.assert_array_equal(full2,on)
    np.testing.assert_array_equal(full,full2)
    assert on[0,0]!=0 and on[0,-1]!=0
    np.testing.assert_allclose(on[0,0],np.sqrt(FS/B)*h[-1],atol=1e-17)
    np.testing.assert_allclose(on[0,-1],2j*np.sqrt(FS/B)*h[0],atol=1e-17)
    np.testing.assert_array_equal(on[0,1:-1],np.zeros(BOUNDARIES-2,complex))
    # Dense operator orientation + normalized thermal variance and correlation.
    phi=boundary_operator(h); jj=np.arange(0,BOUNDARIES,80)
    direct=(np.sqrt(FS/B)*(phi[jj]@zef[0]))
    np.testing.assert_allclose(direct,tr['full_external_unit_boundary'][0,jj],atol=3e-13,rtol=3e-13)
    np.testing.assert_allclose((FS/B)*np.sum(phi[jj]**2,axis=1),1.,atol=5e-14)
    corr=(FS/B)*np.dot(phi[100],phi[101]);offdiag=(FS/B)*np.dot(phi[100],phi[111])
    assert abs(corr)>0 and offdiag==0
    # Shared fixed guarded block API: given same raw draws, broadcast equals
    # explicit repeated bit blocks, while average comparator independent of
    # gated path. No energy normalization even when occupancy is forced 0.
    k=6;given=(mm[:k],chans,bits[0],zt[:k],ze[:k],oo[:k])
    aa=rx.evaluate_given_draws(*given)
    bb=rx.evaluate_given_draws(mm[:k],chans,np.tile(bits[0],(k,1)),zt[:k],ze[:k],oo[:k])
    cc=rx.evaluate_given_draws(mm[:k],chans,bits[0],zt[:k],ze[:k],np.zeros(k))
    for v in VARIANTS:np.testing.assert_array_equal(aa[v],bb[v])
    np.testing.assert_array_equal(aa['gated'],cc['gated'])
    # Reproducibility of full callable with independent noise, conditioned bits.
    u1=rx.simulate_path_grid(mm[:8],chans,np.random.default_rng(43),oo[:8],batch_size=4,bits=bits[0])
    u2=rx.simulate_path_grid(mm[:8],chans,np.random.default_rng(43),oo[:8],batch_size=4,bits=np.tile(bits[0],(8,1)))
    for v in VARIANTS:np.testing.assert_array_equal(u1[v],u2[v])
    # Original and actual multipath noiseless check all channels.
    s0,sd,truth=rx.prepare_desired(bits[:64])
    for k in range(37):
        np.testing.assert_array_equal(modem.detect(rx.a*s0+rx.b[k]*sd),truth)
    # Off/on exact gated vs same multipath average packet decode.
    endpt=rx.evaluate_given_draws(mm[path_count:path_count+2],chans,bits[path_count:path_count+2],
                       zt[path_count:path_count+2],ze[path_count:path_count+2],oo[path_count:path_count+2])
    np.testing.assert_array_equal(endpt['gated'],endpt['average'])
    np.testing.assert_array_equal(endpt['gated'],endpt['energy_matched_average'])
    print('PASS support impulses, fixed bits, RNG reproducibility, endpoints, noiseless all 37',flush=True)
    # Save actual trajectory paths and small exact replay evidence.
    with (HERE/'test_actual_paths.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['trial','tau_us','x0','x1000','x_minus_5','payload_jumps','support_plus_jumps','exact_occupancy','sampled_occupancy','jump_times_us'])
        for row,j in zip(rows,jumps_all):w.writerow(row+[json.dumps(j.tolist())])
    np.savez_compressed(HERE/'parity_trace.npz',indices=inds,mask=m,mask_times_us=MASK_TIMES_US,
        payload_bits=tr['truth'],guarded_bits=bd,
        thermal_unit_boundary=tr['thermal_unit_boundary'],gated_external_unit_boundary=tr['gated_external_unit_boundary'],
        full_external_unit_boundary=tr['full_external_unit_boundary'],direct_boundary=tr['direct_boundary'],
        delayed_boundary=tr['delayed_boundary'],occupancy=u,
        channels=chans,gated_errors=oo_fast['gated'],average_errors=oo_fast['average'])
    r={'seed':SEED,'passed':True,'actual_trajectories':path_count,'deterministic_masks':6,
      'channel_indices':chans.tolist(),'max_payload_jumps':max(row[5] for row in rows),
      'total_payload_jumps':sum(row[5] for row in rows),
      'mask_times_us':[float(MASK_TIMES_US[0]),float(MASK_TIMES_US[-1])],
      'sample_time_us':1e6/FS,'full_waveform_parity_paths':len(m),'full_waveform_decisions_checked':int(full_count),
      'projection_decisions_checked':int(n_dec),'max_noise_projection_abs_error':max_proj_diff,
      'max_numpy_projection_abs_error':max_np_diff,'max_delayed_filter_order_abs_error':max_des_diff,
      'max_combined_waveform_boundary_abs_error':max_ret_diff,
      'fast_full_evaluator_total_seconds':t_fast,'fft_phase_evaluator_total_seconds':t_fft,
      'numpy_phase_first_batch_seconds':t_np,'accelerated_C_available':bool(_get_lib() is not None),
      'adjacent_complex_boundary_covariance_full_on':float(corr),'11_boundaries_apart_covariance':float(offdiag),
      'original_input_hashes':rx.input_hashes(),'runtime_seconds':time.time()-t0}
    (HERE/'parity_results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2),flush=True)
if __name__=='__main__':main()
