"""Fresh paired phase receiver parity, independent direct FIR and LinkBudget."""
from pathlib import Path
import copy,json,time
import numpy as np
from scipy.signal import fftconvolve
from calibrate_step4 import (HERE,ROOT,TrajectoryPHY,desired,project,detect,conditional_paths,_white,
    MASK_SAMPLES,L,NK,PHASES,P,TAU,make_blocks,atomic_json)
from trajectory_phy import phy,HALF,FS,SPS,modem,project_noise,B as BW
from calibrate_bank import phase_coef
SEED=41810372

def main():
    t=time.monotonic();rx=TrajectoryPHY();rr=np.random.default_rng(SEED)
    bits=rr.integers(0,2,(1,592),dtype=np.uint8);S,T=desired(rx,bits);s,truth=S[0],T[0];b=bits[0];
    phase=phase_coef(rx);orig=rx.b.copy();active=rx.jscale>0
    for g,q in enumerate(PHASES):
        cfg=copy.deepcopy(rx.config);cfg['link']['second_path_phase_rad']+=q*np.pi/2
        rep=phy.Radio(cfg,ROOT/'review_gate'/'wireless'/'pinned');lk=cfg['link'];r=lk['second_path_relative_amplitude'];a=(1+r*r)**-.5
        ph=lk['second_path_phase_rad']-2*np.pi*(rep.freq-lk['reference_frequency_mhz'])*lk['second_path_delay_ns']*1e-3
        direct=a*r*np.exp(1j*ph);np.testing.assert_allclose(phase[g],direct,atol=2e-15,rtol=2e-15)
        np.testing.assert_allclose(rx.pref*abs(rx.a+phase[g])**2,rep.data,rtol=4e-14,atol=0.);np.testing.assert_array_equal(rep.ext_e,rx.radio.ext_e);assert rep.ne==rx.radio.ne
    masks=[np.zeros((1,MASK_SAMPLES),bool),np.ones((1,MASK_SAMPLES),bool)]
    for x in (0,1):
        for y in (0,1):masks.append(conditional_paths(2,x,y,P,TAU,rr).states())
    m=np.concatenate(masks);n=len(m);zt=_white(rr,m.shape);ze=_white(rr,m.shape)
    nt,ng=project(zt,ze,m,rx.h)
    tt,_,tg=project_noise(zt,ze,m,rx.h,'polyphase');np.testing.assert_array_equal(nt,tt);np.testing.assert_array_equal(ng,tg)
    fft,_,ffg=project_noise(zt,ze,m,rx.h,'fft');np.testing.assert_allclose(nt,fft,atol=2e-14,rtol=2e-14);np.testing.assert_allclose(ng,ffg,atol=2e-14,rtol=2e-14)
    full=detect(s,nt*rx.nscale,ng,rx.jscale,truth);skip=detect(s,nt*rx.nscale,ng,rx.jscale,truth,active.astype(np.uint8))
    np.testing.assert_array_equal(skip[:,active],full[:,active]);assert not skip[:,~active].any()
    for g in range(3):
        rx.b=phase[g];ref=rx.evaluate_given_draws(m,np.arange(NK),b,zt,ze,projection='fft',detector='phase')
        np.testing.assert_array_equal(full[g],ref['gated'].T)
    # Independent complete raw desired+noise waveform, select six paths (one each stratum).
    ix=[0,1,2,4,6,8];mm=m[ix];nr=len(ix);tx,_=modem.transmit(np.tile(b,(nr,1)))
    td=fftconvolve(tx,rx.delay_taps[None,:],axes=1,mode='same')
    off=modem.GUARD*SPS-HALF
    th=np.zeros_like(tx);eg=np.zeros_like(tx);th[:,off:off+MASK_SAMPLES]=zt[ix]*np.sqrt(FS/BW)*rx.nscale;eg[:,off:off+MASK_SAMPLES]=ze[ix]*mm*np.sqrt(FS/BW)
    maxerr=0.
    for g in range(3):
        for k in range(NK):
            raw=rx.a*tx+phase[g,k]*td+th+rx.jscale[k]*eg
            y=modem.boundary_samples(modem.filt(raw,rx.h),L);expected=s[g,k]+(nt[ix]*rx.nscale+rx.jscale[k]*ng[ix]);maxerr=max(maxerr,float(np.max(abs(y-expected))))
            np.testing.assert_allclose(y,expected,atol=3e-13,rtol=3e-13);np.testing.assert_array_equal((modem.detect(y)!=truth).any(1),full[g,k,ix])
    rx.b=orig
    out={'pass_all':True,'test_seed':SEED,'new_random_payload':True,'tau_us':TAU,'phase_quarters':PHASES.tolist(),'phase_link_budget_checks':3,'all_six_strata_and_all_37_channels_checked':True,'paired_fft_phase_packet_decisions':int(full.size),'independent_full_waveform_packet_decisions':int(3*NK*nr),'max_boundary_difference':maxerr,'C_polyphase_bitwise_parity':True,'max_fft_project_difference':float(max(np.max(abs(nt-fft)),np.max(abs(ng-ffg)))),'uncoupled_skip_exact':True,'elapsed_s':time.monotonic()-t}
    atomic_json(HERE/'phase_parity.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
