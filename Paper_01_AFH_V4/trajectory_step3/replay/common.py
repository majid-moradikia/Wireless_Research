"""Common exact pinned-protocol utilities and independent trajectory risk LUT."""
from pathlib import Path
import os,sys,json,hashlib
from math import fsum
import numpy as np
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
ORIG=WORK/'review_gate/simulation/Paper_01_AFH'
sys.path[:0]=[str(ORIG/'src'),str(ORIG/'scripts/stage24_25'),str(ORIG/'scripts/stage23')]
import policy
import models
from hops23 import hops
from afh.channel_selection import csa2_channels
from afh.interference import intervals,session_rng,transition
from afh.optimization import BANK,EPS,MOD,circular_mean
P=json.loads((ORIG/'scripts/stage26/protocol.json').read_text())
S23=json.loads((ORIG/'scripts/stage23/protocol23.json').read_text())
ARCH=WORK/'vic_review/stage26'
N=6000;J=32;M=4;H=50;L=5;W=119;K=37;Z=6;B=32
PHASES=np.array([1,2,3]);UIDS=np.arange(1,8);POLICIES=('B2-A','B2-M','B5-R')
GRID=np.arange(1,101)/100.;TRUTH=np.arange(J)*2048;CAL=TRUTH+1024
PI=np.array([.9,.1]);TAUS=(8000,2000,250);SEED=25012411
E=np.arange(N);INDICES=(TRUTH[:,None]+E)%MOD
assert (H,L,N,EPS,W,len(BANK),J)==(policy.H,policy.L,policy.EVENTS,policy.EPS,P['complete_windows'],P['maps'],P['histories'])
assert P['seed_full']==SEED and S23['channel_id_hex'][1:]==P['held_cids']

def validate_persistence(protocol):
    """Allow either historical key and any order, but require each tau exactly once."""
    keys = [k for k in ('external_tau_us', 'tau_external_us') if k in protocol]
    if not keys:
        raise ValueError('Missing external persistence grid')
    for key in keys:
        values = protocol[key]
        if (not isinstance(values, list) or len(values) != len(TAUS)
                or any(type(tau) not in (int, float) for tau in values)
                or sorted(values) != sorted(TAUS)):
            raise ValueError(f'{key} must contain exactly {sorted(TAUS)} microseconds')

validate_persistence(P)
assert P['phase_quarter_turns']==PHASES.tolist()
assert not set(P['calibration_cids']).intersection(P['held_cids'])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arraysha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def writej(path,data):
    Path(path).write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
def plan_for(u,calibration):
    if calibration:
        cid=int(P['calibration_cids'][u-1],16)
        aa=(0xA3B2<<16)|(0xA3B2^cid)
    else:aa=int(S23['test_aa_hex'][u],16)
    a=hops(aa)
    # Independent scalar parity is already performed on 14 frozen wrap/anchor
    # counters for each row by hops(). Add deterministic fresh random sample.
    rr=np.random.default_rng(34001+u+100*bool(calibration))
    for m,c in zip(rr.integers(0,38,128),rr.integers(0,65536,128)):
        np.testing.assert_array_equal(a[m,c],csa2_channels(aa,int(c),BANK[int(m)],4))
    return a
def encode(seq):
    a=np.asarray(seq,dtype=np.uint32)
    assert a.shape[-1]==4 and a.max()<37
    return ((a[...,0]*37+a[...,1])*37+a[...,2])*37+a[...,3]
def kernel_from_q(q,tau):
    """Independent exact stratum weights and 430us tail, q (B,4,37,6)."""
    q=np.asarray(q)
    assert q.ndim==4 and q.shape[1:]==(4,37,6) and (q>=0).all() and (q<=1).all()
    p_s=transition(.1,tau,570.)
    tail=transition(.1,tau,430.)
    atom=np.exp(-np.array([.1,.9])*570/tau)
    f=np.zeros((*q.shape[:-1],2,2))
    for x in (0,1):
        dyn=p_s[x].copy();dyn[x]-=atom[x]
        if min(dyn)<-1e-15:raise AssertionError('negative stratum weight')
        np.testing.assert_allclose(atom[x]+dyn.sum(),1.,atol=1e-15)
        f[...,x,:]=atom[x]*q[...,x,None]*tail[x]
        for y in (0,1):
            f[...,x,:]+=dyn[y]*q[...,2+2*x+y,None]*tail[y]
    assert min(f.ravel())>=0
    assert np.max(f-transition(.1,tau,1000.))<3e-15
    return f
def luts(f,seed=19340):
    """Dense exact expectations over shared finite block bank, F [B,4,37,2,2].
    Left/right pair contraction saves repeated all-37^4 event propagation.
    Iid RF reset still shares b, so both laws average after per-block product.
    """
    f=np.asarray(f,float)
    assert f.ndim==5 and f.shape[1:]==(4,37,2,2)
    nb=len(f)
    p=np.einsum('x,bskxy->bsk',PI,f,optimize=False)
    # n = k1*37+k2; o = k3*37+k4, explicit shared b dimension.
    l=np.einsum('bkx,bjxy->kjby',np.einsum('x,bkxy->bky',PI,f[:,0]),f[:,1],optimize=False)
    r=np.einsum('bkxy,bjy->kjbx',f[:,2],f[:,3].sum(axis=-1),optimize=False)
    left=np.ascontiguousarray(l.reshape(37*37,nb*2))
    right=np.ascontiguousarray(r.reshape(37*37,nb*2))
    ordered=(left @ right.T / nb).reshape(-1)
    left0=np.einsum('bk,bj->kjb',p[:,0],p[:,1],optimize=False).reshape(37*37,nb)
    right0=np.einsum('bk,bj->kjb',p[:,2],p[:,3],optimize=False).reshape(37*37,nb)
    reset=(left0 @ right0.T / nb).reshape(-1)
    assert np.max(ordered)<=1+2e-15 and np.min(ordered)>=0
    assert np.max(reset)<=1+2e-15 and np.min(reset)>=0
    # Independent direct ordered and reset evaluation on varied sequences,
    # repeats, extremal indices, exact bit averaging.
    rr=np.random.default_rng(seed)
    hh=np.vstack([rr.integers(0,37,(2048,4)),np.tile(np.arange(37)[:,None],(1,4))])
    codes=encode(hh)
    ss=np.broadcast_to(PI,(len(hh),nb,2)).copy()
    probs=np.ones((len(hh),nb))
    for s in range(4):
        ss=np.einsum('hbx,hbxy->hby',ss,f[:,s,hh[:,s]].transpose(1,0,2,3),optimize=False)
        probs*=p[:,s,hh[:,s]].T
    np.testing.assert_allclose(ordered[codes],ss.sum(axis=-1).mean(axis=-1),atol=2e-15,rtol=2e-13)
    np.testing.assert_allclose(reset[codes],probs.mean(axis=-1),atol=2e-15,rtol=2e-13)
    return reset,ordered
def scores(event,starts):
    """Positive block-prefix/suffix rolling sum with exact fsum decision guards.

    With <=H positive floating additions the relative floating error is
    bounded by gamma_H+2u (<1e-14 for H=50). Recompute all risk entries near
    any of 100 feasibility or restoration thresholds and all near-minimum
    contenders with a conservative wider guard. No thresholds/ties merged.
    Exact historical parity against pinned all-fsum on independent subset.
    """
    ev=np.asarray(event,float)
    assert ev.shape==(38,MOD) and ev.min()>=0 and ev.max()<=1+2e-15
    ca=(starts[:,None]+np.arange(120)*H+L)%MOD
    out=circular_mean(ev,H)[:,ca].transpose(1,2,0).copy()
    th=np.unique(np.r_[EPS*GRID, .8*(EPS*GRID)])
    j=np.searchsorted(th,out)
    dist=np.minimum(abs(out-th[np.clip(j,0,len(th)-1)]),abs(out-th[np.clip(j-1,0,len(th)-1)]))
    maybe_threshold=dist<=1e-15
    best=out.min(axis=-1,keepdims=True)
    near=(out-best)<=1e-13*np.maximum(best,1e-285)
    # Exact zeros equal by nonnegativity: no risk rank ambiguity.
    maybe_ties=near & (near.sum(axis=-1,keepdims=True)>1) & (out>0)
    for h,t,k in zip(*np.where(maybe_threshold|maybe_ties)):
        out[h,t,k]=fsum(ev[k,(ca[h,t]+np.arange(H))%MOD])/H
    return out
def costs(ind,corr):
    return policy.operating(ind,GRID).mean(axis=1),policy.operating(corr,[1.])[0].mean(axis=0)
def fit(cost_table):
    sweep,target=(np.mean(x,axis=0) for x in zip(*cost_table))
    factor=policy.match(GRID,sweep,target)
    # Independent tie rule exactly rounded as Stage26.
    z=min(range(len(GRID)),key=lambda i:(round(abs(sweep[i,0]-target[0]),12),
                    round(abs(sweep[i,1]-target[1]),12),-GRID[i]))
    assert factor==GRID[z]
    return sweep,target,factor
def schedule(ind,corr,factor):
    entries={}
    for name in POLICIES:
        score=corr if name=='B5-R' else ind
        sf=factor if name=='B2-M' else 1.
        dec={k:a[0] for k,a in policy.schedule(score,[sf]).items()}
        active=policy.expand(dec['chosen'])
        assert active.shape==(J,N) and not active[:,:L].any()
        np.testing.assert_array_equal(active[:,L::H],dec['chosen'])
        np.testing.assert_array_equal((active[:,1:]!=active[:,:-1]).sum(axis=1),dec['changed'].sum(axis=1))
        entries[name]=(active,dec)
    return entries
def exact_spans(tau,j):
    # Original same continuous stationary path in shifted time coordinates;
    # relative physical DATA start +5us, not nominal occupancy archive window.
    return intervals(session_rng(int(j),'external',SEED),.1,tau,N*10000)
def strata(spans):
    """Classify true continuous jumps on (a,a+570], no sampled mask proxy."""
    a=np.arange(N,dtype=float)[:,None]*10000+np.arange(4)*1000
    b=a+570.
    flat=np.asarray(spans,dtype=float).ravel()
    assert np.all(np.diff(flat)>=0)
    n0=np.searchsorted(flat,a,side='right')
    n1=np.searchsorted(flat,b,side='right')
    x=n0%2;y=n1%2
    cnt=n1-n0
    np.testing.assert_array_equal(y,x^(cnt%2))
    z=np.where(cnt==0,x,2+2*x+y).astype(np.uint8)
    assert z.max()<6 and np.all((z<2)==(cnt==0))
    return z,cnt,x,y
def window_mean(v):return v[...,L:L+H*W].reshape(*v.shape[:-1],W,H).mean(axis=-1)
