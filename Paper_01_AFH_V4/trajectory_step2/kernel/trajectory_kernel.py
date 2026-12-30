"""Step 2 shifted-boundary trajectory-conditioned DATA failure-transition estimator.
Exact CTMC exponential holds on a shifted support. No-transition atom and
dynamic support endpoint strata have exact probabilities; conditional path
samples use truncated first hold then rejection on support endpoint.
Receiver outcomes are from the validated discrete waveform primitive.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import sys,time,math
import numpy as np
from scipy.stats import beta
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step1/waveform'))
from trajectory_phy import (TrajectoryPHY,L,SPS,FS,MASK_SAMPLES,MASK_TIMES_US,
    PAYLOAD_SAMPLES,HALF,modem,project_noise,_packet_error)
DELTA_US=1000.
SUPPORT_US=570.
TAIL_US=DELTA_US-SUPPORT_US
STATE_TIMES_US=MASK_TIMES_US+5.
assert STATE_TIMES_US[0]==0 and STATE_TIMES_US[-1]==SUPPORT_US

@dataclass
class ConditionalPaths:
    start:int
    end:int
    tau_us:float
    p:float
    jumps:np.ndarray
    proposed:int
    accepted_before_truncation:int
    first_jump_conditioned:bool=True
    @property
    def n(self):return len(self.jumps)
    def states(self,times=STATE_TIMES_US):
        t=np.asarray(times,float)
        if t.ndim!=1:raise ValueError('times must be one-dimensional')
        out=np.full((self.n,len(t)),self.start,bool)
        for j in self.jumps.T:out^=j[:,None]<=t[None,:]
        return out
    @property
    def jump_counts(self):return np.isfinite(self.jumps).sum(axis=1)

def transition(t_us,p,tau_us):
    if not(0<p<1 and tau_us>0 and t_us>=0):raise ValueError('need 0<p<1,tau>0,t>=0')
    q=-np.expm1(-t_us/tau_us)
    return np.array([[1-p*q,p*q],[(1-p)*q,1-(1-p)*q]])

def stratum_weights(start,p,tau_us):
    """Known [support-no-jump, dynamic-end-0, dynamic-end-1] weights."""
    lam=(p if start==0 else 1-p)/tau_us
    wjump=-np.expm1(-lam*SUPPORT_US)
    P=transition(SUPPORT_US,p,tau_us)
    dyn=np.empty(2)
    dyn[1-start]=P[start,1-start]
    # Stable cancellation: total jump probability minus odd jump probability.
    dyn[start]=wjump-dyn[1-start]
    w=np.r_[1-wjump,dyn]
    if np.any(w<0) or not np.isclose(w.sum(),1,rtol=0,atol=5e-14):
        raise AssertionError('invalid stratum weights')
    assert np.allclose(w[1:]+(np.eye(2)[start]*w[0]),P[start],atol=5e-15,rtol=5e-15)
    return w

def generate_holds(n,start,p,tau_us,horizon,rng,first_conditioned=False):
    """Vectorized actual exponential holds, padded inf. Optional conditioning
    on first jump ≤ horizon via inverse truncated exponential CDF.
    """
    if n<1:raise ValueError('need positive path size')
    rates=np.array([p,1-p])/tau_us
    if min(rates)<=0 or horizon<=0:raise ValueError('invalid rates/horizon')
    t=np.zeros(n); state=np.full(n,start,np.uint8); live=np.arange(n); cols=[]
    if first_conditioned:
        prob=-np.expm1(-rates[start]*horizon)
        # Uniform open interval, numerically exclude exact zero or one.
        u=np.clip(rng.random(n),np.finfo(float).eps,np.nextafter(1.,0.))
        first=-np.log1p(-u*prob)/rates[start]
        if not np.all((first>0)&(first<=horizon)):raise AssertionError('truncated hold')
        cols.append(first);t=first.copy();state^=1
    while len(live):
        nxt=t[live]+rng.exponential(1./rates[state[live]])
        reached=nxt<=horizon
        sel=live[reached]
        if not len(sel):break
        arr=np.full(n,np.inf);arr[sel]=nxt[reached]
        cols.append(arr);t[sel]=nxt[reached];state[sel]^=1;live=sel
    jumps=np.column_stack(cols) if cols else np.empty((n,0))
    if jumps.shape[1]>1:
        assert np.all((~np.isfinite(jumps[:,1:]))|(jumps[:,1:]>jumps[:,:-1])), 'non-increasing actual jump times'
    assert np.all((~np.isfinite(jumps))|((jumps>0)&(jumps<=horizon))), 'jump outside support'
    np.testing.assert_array_equal(state,(start^((np.isfinite(jumps).sum(axis=1))%2)))
    return jumps,state

def conditional_paths(n,start,end,p,tau_us,rng):
    """Exact conditional on ≥1 support jump and support-end state end.
    Accept first n qualifying iid proposals; no jump-count cap.
    """
    w=stratum_weights(start,p,tau_us); prob=w[1+end]/w[1:].sum()
    if prob<=0:raise ValueError('support-end dynamic stratum has zero mass')
    parts=[];total=0;proposals=0;accepted=0
    while total<n:
        batch=max(64,min(200000,int(math.ceil((n-total)*1.15/prob))))
        j,s=generate_holds(batch,start,p,tau_us,SUPPORT_US,rng,first_conditioned=True)
        ix=np.flatnonzero(s==end)
        proposals+=batch;accepted+=len(ix)
        take=ix[:n-total]
        if len(take):parts.append(j[take]);total+=len(take)
    m=max(a.shape[1] for a in parts)
    j=np.vstack([np.pad(a,((0,0),(0,m-a.shape[1])),constant_values=np.inf) for a in parts])
    out=ConditionalPaths(start,end,tau_us,p,j,proposals,accepted)
    if not np.all((out.jump_counts>=1)&((start^(out.jump_counts%2))==end)):raise AssertionError('bad endpoint')
    return out

def _white(rng,shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)

class KernelReceiver:
    """Gated-only efficient facade to validated Step1 receiver.

    If block_bank is supplied (B,592), every bit sequence is fixed and guarded;
    path and raw disturbance draws are common across blocks for paired
    comparisons, conditional per-block estimates distinct. If None, each trial
    draws independent random guarded bits, not a shared retransmission.
    """
    def __init__(self,rx=None,block_bank=None):
        self.rx=rx if rx is not None else TrajectoryPHY()
        self.fixed=block_bank is not None
        if self.fixed:
            bank=np.asarray(block_bank)
            if bank.ndim!=2 or bank.shape[1]!=L+2*modem.GUARD or not np.all((bank==0)|(bank==1)):
                raise ValueError('B ×592 guarded binary block bank required')
            self.s0,self.sd,self.truth=self.rx.prepare_desired(bank)
            self.nb=len(bank)
        else:self.nb=1

    def given_draws(self,masks,channels,zt,ze,bits=None,pair_endpoints=False):
        """Gated errors shape (B,N,K); pair_endpoints adds trailing x axis.
        For pair_endpoints, use exactly same thermal and full external drives
        for constant OFF/ON; actual supplied mask ignored.
        """
        m=np.asarray(masks,np.uint8);n=len(m);c=np.asarray(channels,int)
        if m.shape!=(n,MASK_SAMPLES) or c.ndim!=1 or np.any((c<0)|(c>=37)):
            raise ValueError('invalid path support/channels')
        if not np.all((m==0)|(m==1)):raise ValueError('mask must be binary')
        if self.fixed:
            per_block=[(self.s0[b:b+1],self.sd[b:b+1],self.truth[b:b+1]) for b in range(self.nb)]
        else:
            if bits is None or np.asarray(bits).shape!=(n,L+2*modem.GUARD):
                raise ValueError('random-block primitive requires explicit trial bits')
            per_block=[self.rx.prepare_desired(bits)]
        nt,nf,ng=project_noise(zt,ze,m,self.rx.h)
        nt*=self.rx.nscale
        out=np.empty((self.nb,n,len(c),2) if pair_endpoints else (self.nb,n,len(c)),bool)
        if pair_endpoints:
            z0=np.zeros(n)
        for b,(s0,sd,truth) in enumerate(per_block):
            if self.fixed:
                truth=np.broadcast_to(truth,(n,L))
            for i,k in enumerate(c):
                s=self.rx.a*s0+self.rx.b[k]*sd
                if self.fixed:s=np.broadcast_to(s,(n,L+1))
                if pair_endpoints:
                    off=_packet_error(s,nt,nf,z0,truth)
                    on=_packet_error(s,nt,nf,np.full(n,self.rx.jscale[k]),truth)
                    out[b,:,i,0]=off;out[b,:,i,1]=on
                    if self.rx.jscale[k]==0:np.testing.assert_array_equal(off,on)
                else:
                    out[b,:,i]=_packet_error(s,nt,ng,np.full(n,self.rx.jscale[k]),truth)
        return out

    def simulate(self,masks,channels,rng,batch_size=64,pair_endpoints=False):
        m=np.asarray(masks,np.uint8); n=len(m); c=np.asarray(channels,int)
        out=np.empty((self.nb,n,len(c),2) if pair_endpoints else (self.nb,n,len(c)),bool)
        for i in range(0,n,batch_size):
            sl=slice(i,min(i+batch_size,n)); size=sl.stop-sl.start
            bits=None if self.fixed else rng.integers(0,2,(size,L+2*modem.GUARD),dtype=np.uint8)
            shape=(size,MASK_SAMPLES)
            out[:,sl]=self.given_draws(m[sl],c,_white(rng,shape),_white(rng,shape),bits,pair_endpoints)
        return out

@lru_cache(maxsize=None)
def cp(e,n,alpha):
    """Two-sided exact Clopper-Pearson binomial interval. No floor smoothing."""
    if n<1 or not 0<=e<=n:raise ValueError('invalid count')
    return (0 if e==0 else float(beta.ppf(alpha/2,e,n-e+1)),
            1 if e==n else float(beta.ppf(1-alpha/2,e+1,n-e)))

def assemble_kernel(atom_counts,n_atom,dynamic_counts,n_dynamic,channels,active,p,tau_us,
                    whole_component_count):
    """Per-row F checkpoint, atom counts B×K×x, dyn B×K×x×support_end.
    n_dynamic can be scalar or (2,2) per start/support-end. Exact stratum
    weights avoid Monte Carlo endpoint misnormalization F>P even at q=1.
    For zero coupling use exact structural F=q_atom_off P(DELTA).
    """
    ac=np.asarray(atom_counts,int);dc=np.asarray(dynamic_counts,int)
    nb,nc,_=ac.shape
    nd=np.broadcast_to(n_dynamic,(2,2))
    if dc.shape!=(nb,nc,2,2):raise ValueError('dynamic counts shape mismatch')
    atom_q=ac/n_atom; dyn_q=dc/nd
    P=transition(DELTA_US,p,tau_us);tail=transition(TAIL_US,p,tau_us)
    shapes=(nb,nc,2,2)
    F=np.zeros(shapes);lo=np.zeros(shapes);hi=np.zeros(shapes)
    slo=np.zeros(shapes);shi=np.zeros(shapes)
    # Per row simultaneous for its two ending states: 3 conditional q cells.
    arow=.05/3
    aall=.05/whole_component_count
    for b in range(nb):
        for c,k in enumerate(channels):
            if not active[k]:
                # No external disturbance: arbitrary actual path has exactly
                # same conditional receiver outcome law as whole OFF.
                assert ac[b,c,0]==ac[b,c,1]
                q=atom_q[b,c,0]
                l,h=cp(int(ac[b,c,0]),n_atom,arow)
                sl,sh=cp(int(ac[b,c,0]),n_atom,aall)
                F[b,c]=q*P;lo[b,c]=l*P;hi[b,c]=h*P
                slo[b,c]=sl*P;shi[b,c]=sh*P
                continue
            for x in (0,1):
                w=stratum_weights(x,p,tau_us)
                v=np.array([atom_q[b,c,x],dyn_q[b,c,x,0],dyn_q[b,c,x,1]])
                coeff=w[:,None]*tail[[x,0,1],:]
                F[b,c,x]=v@coeff
                counts=[(int(ac[b,c,x]),n_atom),(int(dc[b,c,x,0]),int(nd[x,0])),
                        (int(dc[b,c,x,1]),int(nd[x,1]))]
                ci=np.array([cp(e,n,arow) for e,n in counts])
                sc=np.array([cp(e,n,aall) for e,n in counts])
                lo[b,c,x]=ci[:,0]@coeff;hi[b,c,x]=ci[:,1]@coeff
                slo[b,c,x]=sc[:,0]@coeff;shi[b,c,x]=sc[:,1]@coeff
    for arr in (F,lo,hi,slo,shi):
        if np.any(arr<-2e-15) or np.max(arr-P)>5e-15 or np.max(arr.sum(axis=-1)-1)>5e-15:
            raise AssertionError('nonnegative F<=P/substochastic invariant failed')
    for lb,ub in ((lo,hi),(slo,shi)):
        assert np.all(lb<=F+5e-15) and np.all(F<=ub+5e-15)
    return dict(F=F,F_lo=lo,F_hi=hi,F_sim_lo=slo,F_sim_hi=shi,
                P=P,tail=tail,atom_q=atom_q,dynamic_q=dyn_q,
                weights=np.array([stratum_weights(x,p,tau_us) for x in (0,1)]))
