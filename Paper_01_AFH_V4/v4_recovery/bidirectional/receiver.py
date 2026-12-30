"""V4 independent synthetic response and joint-activity model.

No frozen input modified. Same LE1M guarded GFSK/FIR/delay/noise convention as
V3 DATA at 80 uncoded new response bits. Explicit per-sample desense gain on
desired waveform BEFORE FIR, and independent Gaussian-equivalent leakage.
This is a phenomenological extension, not BLE acquisition/NESN/hardware model.
"""
from pathlib import Path
import sys, math
import numpy as np
from scipy.signal import fftconvolve
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'trajectory_step2/kernel'),str(ROOT/'trajectory_step1/waveform')]
from trajectory_kernel import generate_holds, transition, _white
from trajectory_phy import TrajectoryPHY, modem, phy, FS, B, SPS, HALF, FIR_LENGTH, L, MASK_SAMPLES, project_noise, _packet_error
RESPONSE_BITS=80; RESPONSE_SUPPORT=90.; DATA_SUPPORT=570.; SE=1000.; A_OFFSET=710.; GAP_DA=A_OFFSET-DATA_SUPPORT; GAP_AD=SE-A_OFFSET-RESPONSE_SUPPORT
# Offset between *shifted* starts = nominal response offset (equal margins).
assert (GAP_DA,GAP_AD)==(140.,200.)
RESPONSE_TIMES=np.arange((RESPONSE_BITS*SPS+2*HALF)+1)*1e6/FS
P=.1; TAUX=8000.; TAUY=2000.; PHASES=np.arange(1,4); CHANNELS=np.arange(37)
SCENARIOS=('quiet','external only','local only','combined')
ALPHAS=(0.,.5,1.)

def Pz(t):
    return np.kron(transition(t,P,TAUX),transition(t,P,TAUY))

def components(duration,p,tau):
    """C[x,z,y] exact continuous no-jump or dynamic endpoint weights."""
    PP=transition(duration,p,tau); ret=np.zeros((2,6,2))
    for x in (0,1):
        atom=np.exp(-([p,1-p][x]/tau)*duration)
        ret[x,x,x]=atom
        for y in (0,1):
            d=PP[x,y]-(atom if x==y else 0.)
            if d<0:raise RuntimeError('negative weight')
            ret[x,2+2*x+y,y]=d
    np.testing.assert_allclose(ret.sum(1),PP,atol=2e-15)
    return ret

def stratum_masks(n,z,p,tau,rng,duration,times):
    """Independent exact conditional paths via truncated-first-hold + end rejection."""
    if z<2:return np.full((n,len(times)),z,dtype=np.uint8)
    x=(z-2)//2; y=(z-2)%2; C=components(duration,p,tau)
    mass=C[x,z,y]; jump=C[x,2:].sum()
    acc=mass/jump
    if not(0<acc<=1):raise RuntimeError('infeasible stratum')
    chunks=[]; total=0
    while total<n:
        batch=min(200000,max(64,int(math.ceil((n-total)*1.15/acc))))
        jumps,end=generate_holds(batch,x,p,tau,duration,rng,first_conditioned=True)
        zz=jumps[end==y][:n-total]
        if len(zz):chunks.append(zz); total+=len(zz)
    result=np.empty((n,len(times)),dtype=np.uint8); i=0
    for a in chunks:
        m=np.full((len(a),len(times)),x,bool)
        for t in a.T:m^=t[:,None]<=times[None,:]
        result[i:i+len(a)]=m;i+=len(a)
    assert (result[:,0]==x).all() and (result[:,-1]==y).all()
    return result

def sampled_full_masks(n,p,tau,rng,times):
    """Independent stationary CTMC paths, arbitrary (flattened) increasing grid."""
    tm=np.asarray(times,float); assert tm.min()>=0
    state=rng.random(n)<p; result=np.empty((n,len(tm)),np.uint8)
    for x in (0,1):
        ix=np.flatnonzero(state==x)
        if not len(ix):continue
        jumps,end=generate_holds(len(ix),x,p,tau,tm.max(),rng)
        m=np.full((len(ix),len(tm)),x,bool)
        for t in jumps.T:m^=(t[:,None]<=tm[None,:])
        result[ix]=m
    return result

class ReversePHY:
    def __init__(self):
        self.forward=TrajectoryPHY(); r=self.forward.radio
        self.h=self.forward.h
        cfg=self.forward.config
        self.pref=phy.dbm_to_w(cfg['link']['desired_ack_ref_dbm'])
        self.ampX=np.sqrt(r.ext_p/self.pref)
        self.ampY=np.sqrt(r.leak/self.pref)
        self.ampN=np.sqrt(r.noise_phone/self.pref)
        self.gY=np.sqrt(r.busy_gain)
        self.a=self.forward.a
        self.b=self.forward.b[None,:]*np.exp(1j*PHASES[:,None]*np.pi/2)
        assert np.isclose(self.gY,10**(-3/20))
        np.testing.assert_allclose(r.leak.max(),phy.dbm_to_w(-90),rtol=1e-12)
    def project(self,z):
        # Exact finite FIR projection from support to symbol boundaries; no
        # clipping of desired or disturbance, 1 MHz ENBW scaling separate.
        w=np.lib.stride_tricks.sliding_window_view(z,FIR_LENGTH,axis=1)[:,::SPS,:]
        assert w.shape[1:]==(RESPONSE_BITS+1,FIR_LENGTH)
        return np.einsum('nbm,m->nb',w,self.h[::-1],optimize=False)
    def components(self,bits,y):
        """Unfiltered direct/reflected support and gate-attenuated sampled desired.
        Delayed prefilter desired is fractionally delayed before sample gain/FIR.
        """
        tx,_=modem.transmit(bits); delayed=fftconvolve(tx,self.forward.delay_taps[None,:],mode='same',axes=1)
        start=modem.GUARD*SPS-HALF
        d0=tx[:,start:start+len(RESPONSE_TIMES)]
        d1=delayed[:,start:start+len(RESPONSE_TIMES)]
        gain=np.where(y,self.gY,1.)
        return (self.project(d0),self.project(d1),self.project(d0*gain),self.project(d1*gain))
    def evaluate(self,bits,x,y,thermal,external,local,phases=None,channels=None):
        """Return error bool (scenarios, phases, channels, independent trials)."""
        pidx=np.arange(3) if phases is None else np.asarray(phases,int)
        kidx=CHANNELS if channels is None else np.asarray(channels,int)
        n=len(bits); assert bits.shape==(n,RESPONSE_BITS+2*modem.GUARD)
        assert x.shape==y.shape==thermal.shape==external.shape==local.shape==(n,len(RESPONSE_TIMES))
        s0,s1,g0,g1=self.components(bits,y)
        truth=bits[:,modem.GUARD:modem.GUARD+RESPONSE_BITS]
        zt=self.project(thermal)*np.sqrt(FS/B)*self.ampN
        zx=self.project(external*x)*np.sqrt(FS/B)
        zy=self.project(local*y)*np.sqrt(FS/B)
        a=self.a;b=self.b[pidx][:,kidx]
        # shape phase × channel × trial × boundary, batch size <=128
        sig=a*s0[None,None,:,:]+b[:,:,None,None]*s1[None,None,:,:]
        sigg=a*g0[None,None,:,:]+b[:,:,None,None]*g1[None,None,:,:]
        nx=self.ampX[kidx,None,None]*zx[None,:,:]
        ny=self.ampY[kidx,None,None]*zy[None,:,:]
        quiet=sig+zt[None,None,:,:]
        local_only=sigg+zt[None,None,:,:]+ny[None,:,:,:]
        result=[]
        for z in (quiet,quiet+nx[None,:,:,:],local_only,local_only+nx[None,:,:,:]):
            # exactly same decision rule as V3: sign of imaginary differential.
            bh=np.imag(z[...,1:]*np.conj(z[...,:-1]))>0.
            result.append((bh!=truth[None,None,:,:]).any(axis=-1))
        return np.stack(result)
    def simulate(self,x,y,rng,batch=64,phases=None,channels=None):
        """Independent random guarded response bits and residual draws per trial."""
        n=len(x); np_=3 if phases is None else len(phases); nk=37 if channels is None else len(channels)
        out=np.zeros((4,np_,nk,n),bool)
        for lo in range(0,n,batch):
            hi=min(n,lo+batch); sl=slice(lo,hi); m=hi-lo
            bits=rng.integers(0,2,(m,RESPONSE_BITS+2*modem.GUARD),dtype=np.uint8)
            dims=(m,len(RESPONSE_TIMES))
            out[:,:,:,sl]=self.evaluate(bits,x[sl],y[sl],_white(rng,dims),_white(rng,dims),_white(rng,dims),phases,channels)
        return out
