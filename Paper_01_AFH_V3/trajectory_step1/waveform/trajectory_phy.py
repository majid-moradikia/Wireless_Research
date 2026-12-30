"""Trajectory-conditioned synthetic LE1M DATA receiver.

Discrete sampled prefilter CTMC gate, proper-complex Gaussian noise, exact 81
tap FIR at symbol-boundary rows; 560 uncoded random bits, ideal timing, original
GFSK and two-path waveform approximated by 49-tap fractional delay.
No energy normalization of actual gated interference. The conditional packet
failure for an actual mask is evaluated by sampling joint complex Gaussian
boundary vector, not by independent bit trials or average SINR.
"""
from __future__ import annotations
from pathlib import Path
import ctypes, hashlib, json, os, subprocess, sys, tempfile
import numpy as np
from scipy.signal import fftconvolve
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'review_gate'/'wireless'
sys.path.insert(0,str(OLD/'legacy_evidence'))
sys.path.insert(0,str(OLD/'pinned'))
import paper01_gfsk as modem
import phy
L=560
SPS=8
FS=8e6
B=1e6
HALF=40
FIR_LENGTH=81
PAYLOAD_SAMPLES=L*SPS
BOUNDARIES=L+1
MASK_SAMPLES=PAYLOAD_SAMPLES+2*HALF+1
MASK_TIMES_US=np.arange(-HALF,PAYLOAD_SAMPLES+HALF+1,dtype=float)*1e6/FS
BOUNDARY_TIMES_US=np.arange(BOUNDARIES,dtype=float)*SPS*1e6/FS
VARIANTS=('gated','average','energy_matched_average','scalar_average')
assert MASK_TIMES_US[0]==-5 and MASK_TIMES_US[-1]==565 and MASK_SAMPLES==4561

def fracdelay_taps(d,half=24):
    """Normalized 49-tap centered windowed sinc for d-sample delay."""
    n=np.arange(-half,half+1)
    t=np.sinc(n-d)*np.kaiser(len(n),8.6)
    return t/t.sum()

def boundary_operator(h):
    """Dense real 561 ×4561 FIR boundary operator, for derivation/checks.
    Input index n=0 is time -5 us; output j=0 is payload start, t=0.
    """
    h=np.asarray(h,float)
    if h.shape!=(81,): raise ValueError('expected 81 taps')
    phi=np.zeros((BOUNDARIES,MASK_SAMPLES))
    ii=np.arange(BOUNDARIES)[:,None]
    jj=ii*SPS+np.arange(FIR_LENGTH)[None,:]
    phi[ii,jj]=h[::-1]
    return phi

def conditional_covariance(h,mask,nvar,jvar):
    """Proper-complex boundary covariance in given input power units.
    nvar,jvar are admitted thermal and fully ON external disturbance powers,
    not white input per-sample variances. mask is 4561 binary sampled states.
    """
    m=np.asarray(mask)
    if m.shape!=(MASK_SAMPLES,) or not np.all((m==0)|(m==1)):
        raise ValueError('one binary support mask required')
    if min(nvar,jvar)<0: raise ValueError('powers must be nonnegative')
    phi=boundary_operator(h)
    return (FS/B)*((phi*(nvar+jvar*m))@phi.T)

_lib=None
def _get_lib():
    global _lib
    if _lib is not None: return _lib if _lib is not False else None
    try:
        # Unique temp and atomic replace safe during concurrent imports.
        libfile=HERE/'polyphase.so'
        src=HERE/'polyphase.c'
        if not libfile.exists() or src.stat().st_mtime>libfile.stat().st_mtime:
            fd,tmp=tempfile.mkstemp(prefix='polyphase_',suffix='.so',dir=HERE)
            os.close(fd)
            try:
                subprocess.run(['gcc','-O3','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',str(src),'-o',tmp],check=True)
                os.replace(tmp,libfile)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        li=ctypes.CDLL(str(libfile)); ptr=np.ctypeslib.ndpointer
        cp=ptr(np.complex128,flags='C_CONTIGUOUS')
        u8=ptr(np.uint8,flags='C_CONTIGUOUS')
        fp=ptr(np.float64,flags='C_CONTIGUOUS')
        li.project3.argtypes=[cp,cp,u8,fp,ctypes.c_double,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,cp,cp,cp]
        li.project3.restype=None
        li.detect_sum.argtypes=[cp,cp,cp,fp,u8,ctypes.c_size_t,ctypes.c_size_t,u8]
        li.detect_sum.restype=None
        _lib=li
    except (OSError,AttributeError,subprocess.SubprocessError):
        _lib=False
    return _lib if _lib is not False else None

def _as_mask(mask):
    m=np.asarray(mask)
    if m.ndim!=2 or m.shape[1]!=MASK_SAMPLES or not np.all((m==0)|(m==1)):
        raise ValueError(f'masks must be (N,{MASK_SAMPLES}) binary samples')
    return np.ascontiguousarray(m,dtype=np.uint8)

def _np_project(z,h):
    v=np.lib.stride_tricks.sliding_window_view(z,FIR_LENGTH,axis=1)[:,::SPS,:]
    assert v.shape[1:]==(BOUNDARIES,FIR_LENGTH)
    return np.einsum('nbm,m->nb',v,h[::-1],optimize=False)*np.sqrt(FS/B)

def project_noise(thermal_white,external_white,masks,h,method='polyphase'):
    """Project unit proper-complex Gaussian draws over FIR support.
    Returns (thermal, external_full_ON, external_gated), each (N,561).
    Variance when all ON = 1 so multiply by square root admitted power in
    reference units; mask multiplies raw external only, amplitude 0 or 1.
    External full and gated use identical raw draws.
    """
    m=_as_mask(masks); n=len(m)
    zt=np.ascontiguousarray(thermal_white,dtype=np.complex128)
    ze=np.ascontiguousarray(external_white,dtype=np.complex128)
    if zt.shape!=m.shape or ze.shape!=m.shape: raise ValueError('noise draws must match mask shape')
    h=np.ascontiguousarray(h,dtype=float)
    if h.shape!=(FIR_LENGTH,): raise ValueError('invalid FIR')
    if method=='polyphase':
        lib=_get_lib()
        if lib is not None:
            outs=[np.empty((n,BOUNDARIES),dtype=np.complex128) for _ in range(3)]
            lib.project3(zt,ze,m,np.ascontiguousarray(h[::-1]),np.sqrt(FS/B),n,MASK_SAMPLES,BOUNDARIES,SPS,FIR_LENGTH,*outs)
            return tuple(outs)
    if method in ('polyphase','numpy'):
        return tuple(_np_project(z,h) for z in (zt,ze,ze*m))
    if method=='fft':
        ix=HALF+np.arange(BOUNDARIES)*SPS
        return tuple(np.ascontiguousarray(fftconvolve(z,h[None,:],mode='same',axes=1)[:,ix]*np.sqrt(FS/B)) for z in (zt,ze,ze*m))
    raise ValueError('unknown projection method')

def _packet_error(s,t,z,amplitude,truth,method='fast'):
    amp=np.ascontiguousarray(np.broadcast_to(amplitude,(len(truth),)),dtype=float)
    lib=_get_lib() if method=='fast' else None
    if lib is not None:
        out=np.empty(len(truth),np.uint8)
        lib.detect_sum(np.ascontiguousarray(s,dtype=np.complex128),
                       np.ascontiguousarray(t,dtype=np.complex128),
                       np.ascontiguousarray(z,dtype=np.complex128),amp,
                       np.ascontiguousarray(truth,dtype=np.uint8),len(truth),L,out)
        return out.astype(bool)
    y=s+(t+amp[:,None]*z)
    return (modem.detect(y)!=truth).any(axis=1)

class TrajectoryPHY:
    """Original DATA link waveform with actual prefilter sample masks."""
    def __init__(self):
        self.config=json.loads((OLD/'pinned/pilot.json').read_text())
        self.radio=phy.Radio(self.config,OLD/'pinned')
        self.h=modem.receive_filter()
        # Mean admitted variance over payload RF samples t=0..4479; last
        # mask sample t=565 us is used by final boundary but not energy mean.
        w=np.r_[np.convolve(np.ones(PAYLOAD_SAMPLES),self.h**2,mode='full'),0.]*(FS/B)/PAYLOAD_SAMPLES
        np.testing.assert_allclose(w.sum(),1.,rtol=1e-10)
        assert w.shape==(MASK_SAMPLES,)
        self.admitted_weights=w
        ld=self.config['link']
        self.delay=ld['second_path_delay_ns']*1e-9
        self.r=ld['second_path_relative_amplitude']
        self.phi=ld['second_path_phase_rad']-2*np.pi*(self.radio.freq-ld['reference_frequency_mhz'])*1e6*self.delay
        self.a=1/np.sqrt(1+self.r*self.r)
        self.b=self.r*np.exp(1j*self.phi)*self.a
        self.center_gain=self.a+self.b
        self.pref=phy.dbm_to_w(ld['desired_data_ref_dbm'])
        self.nscale=np.sqrt(self.radio.ne/self.pref)
        self.jscale=np.sqrt(self.radio.ext_e/self.pref)
        np.testing.assert_allclose(self.pref*abs(self.center_gain)**2,self.radio.data,rtol=5e-13)
        self.delay_taps=fracdelay_taps(self.delay*FS)

    def prepare_desired(self,bits,return_trace=False):
        """Guarded random bits (N,592)->direct/delayed filtered boundaries
        (N,561) and truth (N,560). May be fixed guarded block repeated by caller.
        """
        bits=np.asarray(bits)
        if bits.ndim!=2 or bits.shape[1]!=L+2*modem.GUARD or not np.all((bits==0)|(bits==1)):
            raise ValueError('need 560 binary data plus 16 guard symbols each side')
        bits=bits.astype(np.uint8,copy=False)
        truth=np.ascontiguousarray(bits[:,modem.GUARD:modem.GUARD+L])
        tx,_=modem.transmit(bits)
        filt=modem.filt(tx,self.h)
        delayed=fftconvolve(filt,self.delay_taps[None,:],mode='same',axes=1)
        s0=np.ascontiguousarray(modem.boundary_samples(filt,L))
        sd=np.ascontiguousarray(modem.boundary_samples(delayed,L))
        out=(s0,sd,truth)
        return (*out,{'tx':tx,'filtered_tx':filt,'filtered_delayed_tx':delayed}) if return_trace else out

    def evaluate_given_draws(self,masks,channels,bits,thermal_white,external_white,occupancy=None,
                             projection='polyphase',detector='fast',return_trace=False):
        """Deterministic paired evaluator for explicit paths, bits, raw noise.
        bits may be (592,) fixed block broadcast to all paths or (N,592)
        batch. Input masks shape (N,4561) on mask_times_us, noise shape same.
        occupancy optionally exact continuous fraction over [0,560 us], for
        average comparison only. gated uses raw 0 or 1 prefilter amplitudes.
        Channels integer vector 0..36. Output bool (N,K) for each variant.
        """
        m=_as_mask(masks); n=len(m)
        c=np.asarray(channels)
        if c.ndim!=1 or c.dtype.kind not in 'iu' or np.any((c<0)|(c>=37)) or len(c)==0:
            raise ValueError('channels must be nonempty integer vector 0..36')
        sf=m[:,HALF:HALF+PAYLOAD_SAMPLES].mean(axis=1)
        if occupancy is None: occ=sf
        else:
            occ=np.asarray(occupancy,float)
            if occ.shape!=(n,) or not np.all(np.isfinite(occ)) or np.any((occ<0)|(occ>1)):
                raise ValueError('occupancy must be finite one scalar fraction per path')
        av=np.clip(np.sum(m*self.admitted_weights[None,:],axis=1),0.,1.)
        bits=np.asarray(bits)
        if bits.ndim==1: bits=np.broadcast_to(bits,(n,bits.size))
        if len(bits)!=n: raise ValueError('need one guarded block per path or one shared block')
        s0,sd,truth=self.prepare_desired(bits)
        zt,ze,zg=project_noise(thermal_white,external_white,m,self.h,method=projection)
        nt=zt*self.nscale
        out={v:np.empty((n,len(c)),bool) for v in VARIANTS}
        for j,k in enumerate(c):
            s=self.a*s0+self.b[k]*sd
            full_amp=self.jscale[k]*np.sqrt(occ)
            adm_amp=self.jscale[k]*np.sqrt(av)
            on_amp=np.full(n,self.jscale[k])
            out['gated'][:,j]=_packet_error(s,nt,zg,on_amp,truth,detector)
            out['average'][:,j]=_packet_error(s,nt,ze,full_amp,truth,detector)
            out['energy_matched_average'][:,j]=_packet_error(s,nt,ze,adm_amp,truth,detector)
            scalar=self.center_gain[k]*s0
            out['scalar_average'][:,j]=_packet_error(scalar,nt,ze,full_amp,truth,detector)
        out['admitted_fraction']=av; out['sampled_fraction']=sf; out['occupancy_fraction']=occ
        if return_trace:
            out['trace']={'direct_boundary':s0,'delayed_boundary':sd,'truth':truth,
              'thermal_unit_boundary':zt,'full_external_unit_boundary':ze,'gated_external_unit_boundary':zg,
              'thermal_scaled_boundary':nt}
        return out

    def simulate_path_grid(self,masks,channels,rng,occupancy=None,batch_size=64,bits=None):
        """Draw independent noise per actual path, random guarded bits unless
        bits supplied as shared (592,) fixed block or per-path (N,592).
        Same data/noise across variants/channels within each comparison trial.
        Does not generate the CTMC paths. Returns failure (N,K) and fractions.
        """
        m=_as_mask(masks); n=len(m); c=list(channels)
        if n==0: raise ValueError('need at least one path')
        if batch_size<1: raise ValueError('positive batch size required')
        if not isinstance(rng,np.random.Generator): raise ValueError('explicit Generator required')
        if occupancy is not None:
            occupancy=np.asarray(occupancy,float)
            if occupancy.shape!=(n,): raise ValueError('occupancy length mismatch')
        if bits is not None:
            bits=np.asarray(bits)
            if bits.shape not in ((L+2*modem.GUARD,), (n,L+2*modem.GUARD)):
                raise ValueError('fixed guarded bits or one guarded block/path required')
        out={v:np.empty((n,len(c)),bool) for v in VARIANTS}
        for v in ('admitted_fraction','sampled_fraction','occupancy_fraction'): out[v]=np.empty(n,float)
        for base in range(0,n,batch_size):
            end=min(base+batch_size,n); b=end-base
            bd=(rng.integers(0,2,(b,L+2*modem.GUARD),dtype=np.uint8) if bits is None else bits if bits.ndim==1 else bits[base:end])
            zt=(rng.normal(size=(b,MASK_SAMPLES))+1j*rng.normal(size=(b,MASK_SAMPLES)))/np.sqrt(2)
            ze=(rng.normal(size=(b,MASK_SAMPLES))+1j*rng.normal(size=(b,MASK_SAMPLES)))/np.sqrt(2)
            sub=self.evaluate_given_draws(m[base:end],c,bd,zt,ze,None if occupancy is None else occupancy[base:end])
            for k in out: out[k][base:end]=sub[k]
        out['metadata']={'variant_labels':list(VARIANTS),'channel_indices':c,'n_packets':n,'batch_size':batch_size,
                         'projection':'polyphase_C' if _get_lib() is not None else 'polyphase_numpy',
                         'support_us':[float(MASK_TIMES_US[0]),float(MASK_TIMES_US[-1])],
                         'sample_time_us':1e6/FS,'mask_samples':MASK_SAMPLES,'gate_renormalization':False,
                         'occupancy_reference':'continuous supplied' if occupancy is not None else 'sampled grid',
                         'bits_reference':'random per trial' if bits is None else 'fixed shared block' if bits.ndim==1 else 'fixed blocks per trial'}
        return out

    def input_hashes(self):
        paths=[OLD/'legacy_evidence/paper01_gfsk.py',OLD/'pinned/phy.py',
             OLD/'pinned/pilot.json',OLD/'pinned/paper01_gfsk_per.csv',OLD/'pinned/paper01_gfsk_ack_per.csv']
        return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

_default=None
def simulate_path_grid(masks,channels,rng,occupancy=None,batch_size=64,bits=None):
    """Module convenience wrapper; explicit RNG, fixed guarded bits optional."""
    global _default
    if _default is None: _default=TrajectoryPHY()
    return _default.simulate_path_grid(masks,channels,rng,occupancy,batch_size,bits)
