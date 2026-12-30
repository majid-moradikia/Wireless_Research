#!/usr/bin/env python3
"""Exact continuous exponential-hold two-state CTMC trajectories (µs).

Condition on a boundary state X(0)=x of the *stationary* two-state process.
Forward holding times use the original model rates p/tau and (1-p)/tau.
The stationary two-state process is reversible: conditional prehistory,
needed only for the receive-filter support, can be sampled independently
backward from x with the same rates. No resets, grids or approximations in
the actual jump process. Sample its binary, right-continuous states only
when applying the prefilter external interference waveform.
"""
from dataclasses import dataclass
import numpy as np

FS_MHZ=8.
W_US=560.
T_US=1000.
GUARD_US=5.
SAMPLE_TICKS=np.arange(-40,4521) # inclusive −5 to +565 µs, 4561 states
SAMPLE_TIMES_US=SAMPLE_TICKS/FS_MHZ
DATA_TICKS=4480

@dataclass
class CTMCBatch:
    p: float
    tau_us: float
    start: int
    forward_jumps_us: np.ndarray # padded +inf, each row sorted increasing
    backward_distances_us: np.ndarray # positive distances backward from 0, padded +inf
    horizon_us: float = T_US
    backward_us: float = GUARD_US

    @property
    def n(self):return self.forward_jumps_us.shape[0]

    def end(self,t=T_US):
        if t<0 or t>self.horizon_us:raise ValueError("End out of generated interval")
        return (self.start^(np.sum(self.forward_jumps_us<=t,axis=1)%2)).astype(np.int8)

    def n_jumps(self,t=T_US):
        if not 0<=t<=self.horizon_us:raise ValueError("Time out of generated interval")
        return (self.forward_jumps_us<=t).sum(axis=1)

    def overlap(self,width=W_US):
        if not 0<width<=self.horizon_us:raise ValueError("Window out of generated interval")
        jumps=self.forward_jumps_us
        signs=(1-2*self.start)*(-1.)**np.arange(jumps.shape[1])
        dur=self.start*width + np.maximum(width-jumps,0.)@signs
        # Boundary equality no occupied measure, floating drift only.
        if not (np.all(dur>=-1e-9) and np.all(dur<=width+1e-9)):
            raise AssertionError("Invalid exact occupancy")
        return np.clip(dur/width,0.,1.)

    def lattice_overlap(self,width=W_US,fs_mhz=FS_MHZ):
        """Average sampled states across [0,width), not including endpoint."""
        count=round(width*fs_mhz)
        assert np.isclose(count,width*fs_mhz)
        jumps=self.forward_jumps_us
        signs=(1-2*self.start)*(-1.)**np.arange(jumps.shape[1])
        later=np.maximum(count-np.ceil(jumps*fs_mhz),0.)
        return np.clip(self.start+(later@signs)/count,0,1)

    def states(self,times_us=SAMPLE_TIMES_US):
        """Boolean [path,time], right-continuous; exact jump-time decisions."""
        t=np.asarray(times_us,dtype=float)
        if t.ndim!=1 or not np.isfinite(t).all() or min(t)<-self.backward_us or max(t)>self.horizon_us:
            raise ValueError("Requested time outside simulated path support")
        out=np.full((self.n,len(t)),self.start,dtype=bool)
        positive=t>=0.
        negative=~positive
        # At a forward jump, X(t) is state after jump (<=). For backward
        # distances, the point at the chronological jump itself is closer
        # to the present state; only earlier distances strictly < −t count.
        for j in self.forward_jumps_us.T:
            out[:,positive] ^= j[:,None] <= t[None,positive]
        for j in self.backward_distances_us.T:
            out[:,negative] ^= j[:,None] < -t[None,negative]
        return out


def _jump_batch(n,p,tau_us,start,duration_us,rng):
    """Vectorized exact alternating exponential holds, no jump-count cap."""
    if start not in (0,1) or not 0<=p<=1 or not (tau_us>0 and duration_us>=0):raise ValueError("Invalid model")
    if p in (0,1):
        if start!=int(p):raise ValueError("Cannot condition stationary path on zero-probability state")
        return np.empty((n,0),dtype=float)
    elapsed=np.zeros(n)
    states=np.full(n,start,dtype=np.int8)
    rates=np.array([p,1-p])/tau_us
    live=np.arange(n)
    cols=[]
    while live.size:
        next_t=elapsed[live]+rng.exponential(1./rates[states[live]])
        reached=next_t<=duration_us
        alive=live[reached]
        if not alive.size:break
        col=np.full(n,np.inf)
        col[alive]=next_t[reached]
        cols.append(col)
        elapsed[alive]=next_t[reached];states[alive]^=1
        live=alive
    if not cols:return np.empty((n,0),dtype=float)
    return np.column_stack(cols)

def sample_batch(n,p,tau_us,start,rng_forward,rng_backward=None, horizon_us=T_US,backward_us=GUARD_US):
    """Sample independent forward and conditional stationary prehistory paths.

    RNG streams separately specified so adding guard neither changes forward
    trajectories nor the nominal payload/link outcome draw schedule.
    """
    if int(n)!=n or n<1:raise ValueError("Expected positive integer n")
    if rng_backward is None:rng_backward=rng_forward
    n=int(n)
    f=_jump_batch(n,p,tau_us,start,horizon_us,rng_forward)
    b=_jump_batch(n,p,tau_us,start,backward_us,rng_backward)
    return CTMCBatch(p,tau_us,start,f,b,horizon_us,backward_us)

def draw_group(n,p,tau_us,start,master_seed=726381):
    """Deterministic independent trajectory streams for each (tau,start)."""
    key=[master_seed,int(round(tau_us*1000)),int(start)]
    rng_f,rng_b=(np.random.default_rng(np.random.SeedSequence([*key,i])) for i in (11,12))
    return sample_batch(n,p,tau_us,start,rng_f,rng_b)
