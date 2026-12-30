"""Independent paired phase-shifted receiver and bank-law invariants."""
from pathlib import Path
import copy,json,time
import numpy as np
from scipy.signal import fftconvolve
from calibrate_bank import (HERE,ROOT,TrajectoryPHY,phase_coef,desired,detect,project,
    make_blocks,coefficients,matrix,rng,NB,PHASES,TAUS,P,NK,L,SPS,FS,BANDWIDTH,MASK_SAMPLES,
    conditional_paths,project_noise,modem,transition,DELTA_US,_white,BWIDTH,
    MASTER,NA,ND,NS,NZ,BITS_ROLE,PATH_ROLE,NOISE_ROLE)
from trajectory_phy import phy,HALF
SEED=640197

def main():
    t0=time.monotonic();rx=TrajectoryPHY();rr=np.random.default_rng(SEED)
    bits=make_blocks();S,T=desired(rx,bits);b=bits[1,17];s=S[1,17];truth=T[1,17]
    h=rx.h;active=rx.jscale>0
    phases=phase_coef(rx);orig=rx.b.copy()
    # Independent direct formula and archived scalar link budget recomputed
    # from shifted config (power normalization, J, N, and phase sign).
    for g,quarter in enumerate(PHASES):
        cfg=copy.deepcopy(rx.config)
        cfg['link']['second_path_phase_rad']+=quarter*np.pi/2
        rep=phy.Radio(cfg,ROOT/'review_gate'/'wireless'/'pinned')
        lk=cfg['link'];r=lk['second_path_relative_amplitude']
        a=(1+r*r)**-.5
        phase=lk['second_path_phase_rad']-2*np.pi*(rep.freq-lk['reference_frequency_mhz'])*lk['second_path_delay_ns']*1e-3
        direct=a*r*np.exp(1j*phase)
        np.testing.assert_allclose(phases[g],direct,atol=2e-15,rtol=2e-15)
        np.testing.assert_allclose(rx.pref*abs(rx.a+phases[g])**2,rep.data,rtol=4e-14,atol=0)
        np.testing.assert_array_equal(rep.ext_e,rx.radio.ext_e)
        assert rep.ne==rx.radio.ne
    masks=[np.zeros((1,MASK_SAMPLES),bool),np.ones((1,MASK_SAMPLES),bool)]
    for tau in TAUS:
        for x in (0,1):
            for end in (0,1):
                pp=conditional_paths(2,x,end,P,tau,rr)
                masks.append(pp.states())
    m=np.concatenate(masks);n=len(m);zt=_white(rr,m.shape);ze=_white(rr,m.shape)
    nt,ng=project(zt,ze,m,h)
    rt,rf,rg=project_noise(zt,ze,m,h,method='polyphase')
    np.testing.assert_array_equal(nt,rt);np.testing.assert_array_equal(ng,rg)
    ft,ff,fg=project_noise(zt,ze,m,h,method='fft')
    np.testing.assert_allclose(nt,ft,atol=2e-14,rtol=2e-14)
    np.testing.assert_allclose(ng,fg,atol=2e-14,rtol=2e-14)
    full=detect(s,nt*rx.nscale,ng,rx.jscale,truth)
    skip=detect(s,nt*rx.nscale,ng,rx.jscale,truth,active.astype(np.uint8))
    np.testing.assert_array_equal(skip[:,active],full[:,active])
    assert not skip[:,~active].any()
    # Full Step1 detector uses raw draws, actual paths and explicitly shifted
    # complex coefficients rather than our compiled fixed-bank implementation.
    k=np.arange(NK)
    for g in range(len(PHASES)):
        rx.b=phases[g]
        ref=rx.evaluate_given_draws(m,k,b,zt,ze,projection='fft',detector='phase')
        np.testing.assert_array_equal(full[g],ref['gated'].T)
    # Independent complete raw-waveform reconstruction on 7 selected paths,
    # two constant, and dynamic across three taus; check all 37 frequencies.
    ix=[0,1,2,8,10,18,24];mm=m[ix];nr=len(ix)
    bd=np.tile(b,(nr,1));tx,_=modem.transmit(bd)
    td=fftconvolve(tx,rx.delay_taps[None,:],axes=1,mode='same')
    off=modem.GUARD*SPS-HALF
    th=np.zeros_like(tx);eg=np.zeros_like(tx)
    th[:,off:off+MASK_SAMPLES]=zt[ix]*np.sqrt(FS/BANDWIDTH)*rx.nscale
    eg[:,off:off+MASK_SAMPLES]=ze[ix]*mm*np.sqrt(FS/BANDWIDTH)
    maxerr=0.
    for g in range(len(PHASES)):
        for k in range(NK):
            raw=rx.a*tx+phases[g,k]*td+th+rx.jscale[k]*eg
            y=modem.boundary_samples(modem.filt(raw,rx.h),L)
            expected=s[g,k]+(nt[ix]*rx.nscale+rx.jscale[k]*ng[ix])
            maxerr=max(maxerr,float(np.max(abs(y-expected))))
            np.testing.assert_allclose(y,expected,atol=3e-13,rtol=3e-13)
            em=(modem.detect(y)!=truth).any(1)
            np.testing.assert_array_equal(em,full[g,k,ix])
    rx.b=orig
    # Distinct seed key namespace and distinct RNG digests across B,slot,
    # strata,tau and train/eval. Randomness quality is not proved by hashes.
    keylist=[]
    for bank in range(2):
        for i in range(NB):
            keylist.append((BITS_ROLE,bank,i))
            for slot in range(NS):
                keylist.append((NOISE_ROLE,bank,i,slot,0,0))
                for tau in TAUS:
                    for z in range(2,6):
                        keylist.extend([(r,bank,i,slot,int(tau),z) for r in [PATH_ROLE,NOISE_ROLE]])
    assert len(set(keylist))==len(keylist)
    dig=[rng(*key).bit_generator.random_raw(2).tobytes() for key in keylist]
    assert len(set(dig))==len(dig)
    for tau in TAUS:
        for q in (np.zeros((2,3,NZ)),np.ones((2,3,NZ))):
            F,C,PP=matrix(q,tau);np.testing.assert_allclose(F,np.broadcast_to(PP*q.flat[0],F.shape),atol=3e-15,rtol=3e-15)
        Q=rr.random((2,3,NB,NS,NK,NZ));F,C,PP=matrix(Q,tau)
        assert np.min(F)>=0 and np.max(F-PP)<=3e-15 and np.max(F.sum(-1))<=1+3e-15
    result=dict(seed=SEED,pass_all=True,phase_quarters=PHASES.tolist(),phase_link_budget_checks=len(PHASES),
        shifted_paths=n-2,constant_paths=2,paired_fft_packet_decisions=int(full.size),
        independent_combined_full_decisions=int(len(ix)*len(PHASES)*NK),max_boundary_error=maxerr,
        projection_c_bitwise_parity=True,projection_fft_max_diff=max(float(np.max(abs(nt-ft))),float(np.max(abs(ng-fg)))),
        uncoupled_skip_exact=True,seed_keys=len(keylist),seed_key_and_first_random_digest_uniqueness=True,
        tested_all_q_extremes=True,elapsed_s=time.monotonic()-t0)
    (HERE/'bank_tests.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
