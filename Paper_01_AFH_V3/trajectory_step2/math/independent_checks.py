#!/usr/bin/env python3
"""Independent analytic/small-grid tests for generalized Step-2 mathematics.
No import from controller, waveform or root generalized-kernel code.
Synthetic path rewards are mathematical counterexamples, not frozen PHY results.
"""
import itertools,math
import numpy as np
from scipy.linalg import expm
from scipy.stats import beta
P_ON=.1; TAU=2.; W=.57; GAP=.43; m=4; PI=np.array([.9,.1]); one=np.ones(2)
rng=np.random.default_rng(123911)
def transition(p,tau,t):
    return expm(np.array([[-p,p],[1-p,p-1]])*(t/tau))
def pi(p):return np.array([1-p,p])
def prod(aa):
    out=np.eye(2)
    for a in aa:out=out@a
    return out
def enum_paths(p=P_ON,tau=TAU,W=W,m=m):
    T=transition(p,tau,W/m)
    return [(x,np.prod([T[i,j] for i,j in zip(x[:-1],x[1:])])) for x in itertools.product([0,1],repeat=m+1)]
PATHS=enum_paths()
def G(reward,p=P_ON,tau=TAU):
    out=np.zeros((2,2))
    for x,pr in enum_paths(p,tau):
        q=reward(x); assert 0<=q<=1
        out[x[0],x[-1]]+=pr*q
    return out
def F(reward):return G(reward)@transition(P_ON,TAU,GAP)
Q=transition(P_ON,TAU,GAP)
# Independent whole-path-chain enumeration, retaining endpoint transition weights.
def enum_risk(rewards):
    """No matrix multiplication; recursive direct enumeration of all sample trajectories."""
    total=0.
    for path_tuple in itertools.product(PATHS,repeat=len(rewards)):
        pr=PI[path_tuple[0][0][0]]
        for i,((path,pth),d) in enumerate(zip(path_tuple,rewards)):
            pr*=pth*d(path)
            if i+1<len(rewards):pr*=Q[path[-1],path_tuple[i+1][0][0]]
        total+=pr
    return total
# Arbitrary position-sensitive synthetic q, including both monotone and nonmonotone paths.
r1=lambda x: .05+.15*x[0]+.4*x[-1]+.1*x[2]
r2=lambda x: .4+.4*x[0]-.35*x[-1]
r3=lambda x: .05+.85*(x[0]==1 and x[-1]==0)+.05*x[0]
for rewards in [[r1],[r1,r2],[r1,r2,r3]]:
    numerical=PI@prod([F(r) for r in rewards])@one
    enumerated=enum_risk(rewards)
    assert abs(numerical-enumerated)<1e-13
    print("shifted path-kernel vs explicit full path enumeration S=",len(rewards),":",numerical,enumerated,"abs",abs(numerical-enumerated))
# Exact constant sampled path decomposition, not the no-continuous-jump atom.
Pstep=transition(P_ON,TAU,W/m); Pfull=transition(P_ON,TAU,W)
GG=G(r1); const=np.diag(np.diag(Pstep)**m)
Gpart=np.zeros((2,2))
for x,pr in PATHS:
    if any(z!=x[0] for z in x):Gpart[x[0],x[-1]]+=pr*r1(x)
Gsplit=np.diag(np.diag(const)*np.array([r1((0,)*(m+1)),r1((1,)*(m+1))]))+Gpart
assert np.max(abs(Gsplit-GG))<1e-13
assert np.max(abs(sum((np.eye(2)[x[0],:,None]*np.eye(2)[x[-1],None,:]*pr for x,pr in PATHS))-Pfull))<1e-13
print("constant/nonconstant sampled path split: max discrepancy",np.max(abs(Gsplit-GG)))
# Shared-block vs independently redrawn block cases, no need to approximate bit correlations.
for name,qs in [("shared positively associated",[[.02,.02,.02,.02],[.2,.2,.2,.2]]),("shared negatively associated",[[.02,.2],[.2,.02]])]:
    qs=np.array(qs)
    shared=np.mean(np.prod(qs,axis=1));indep=np.prod(np.mean(qs,axis=0))
    print(name,"shared risk",shared,"independent-block risk",indep)
    assert shared!=indep
# Actual path-dependent block mixtures; a block latent repeated all attempts vs fresh block each.
blk=[[r1,r2,r3],[lambda x: .02+.05*x[-1],lambda x: .35+.2*x[0],lambda x: .4-.2*x[2]]]
mat=[[F(z) for z in rr] for rr in blk]
shared=.5*sum(PI@prod(f)@one for f in mat)
shared_enum=.5*sum(enum_risk(z) for z in blk)
independent=PI@prod([.5*(a+b) for a,b in zip(*mat)])@one
independent_enum=np.mean([enum_risk([blk[b][i] for i,b in enumerate(which)]) for which in itertools.product([0,1],repeat=3)])
assert abs(shared-shared_enum)<1e-13 and abs(independent-independent_enum)<1e-13 and abs(shared-independent)>1e-6
print("actual trajectory block mixture shared/independent",shared,independent,"direct enum errors",abs(shared-shared_enum),abs(independent-independent_enum))
# General pair covariance with asymmetric start/end sensitivity; and old formula under false time reversal.
def contrast(K,p=P_ON):
    initial=K@one
    final=(pi(p)@K)/pi(p)
    return initial,final
p=P_ON; rho=math.exp(-GAP/TAU)
for name,fn in [("monotone asymmetric",r1),("nonmonotone endpoints",r2)]:
    g=G(fn);f,v=contrast(g)
    q=PI@g@one
    actual=PI@g@Q@g@one-q*q
    exact=p*(1-p)*rho*(v[1]-v[0])*(f[1]-f[0])
    old=p*(1-p)*rho*(f[1]-f[0])**2
    assert abs(actual-exact)<1e-13
    if name=="nonmonotone endpoints":assert fn((1,)*(m+1))>fn((0,)*(m+1)) and exact<0
    print(name,"q",q,"start contrast",np.diff(f)[0],"end contrast",np.diff(v)[0],"exact covariance",exact,"old square-contrast",old)
# Positive association conditional on coordinatewise monotonic q, no need reversible q.
rr=[r1,lambda x:.08+.1*x[1]+.25*x[-1],lambda x:.09+.5*x[0]]
gg=[G(z) for z in rr]
qq=np.array([PI@g@one for g in gg])
delta=np.array([np.diff(g@one)[0] for g in gg])
exact=PI@prod([g@Q for g in gg])@one
lower=np.prod(qq);upper=qq[0]*np.prod(qq[1:]+(1-p)*rho*delta[1:])
assert lower<=exact<=upper
print("monotone asymmetric sequence lower/exact/upper",lower,exact,upper)
# Domination of CTMC paths remains; arbitrary ordered-path reward need not have increasing average.
for pval in [.5,.95]:
    g=G(r3,pval); print("nonmonotone path reward occupancy",pval,"risk",pi(pval)@g@one)
assert pi(.5)@G(r3,.5)@one>pi(.95)@G(r3,.95)@one
# Event kernels, shared blocks *within event* independent across events, count and burst PGF.
H=5;iso=4.4;S=3
# Two possible guarded blocks retained across all attempts in one event, varied event schedule.
Lper=[]
for e in range(H):
    mac=[np.roll(np.array(aa,dtype=object),e%3).tolist() for aa in blk]
    Lb=[prod([F(x) for x in rr])@transition(P_ON,TAU,iso-S*(W+GAP)) for rr in mac]
    Lper.append(Lb)
Lmean=[.5*(x[0]+x[1]) for x in Lper];Pevt=transition(P_ON,TAU,iso)
Jmean=[Pevt-x for x in Lmean]
assert all(np.min(j)>=0 for j in Jmean)
# Compare binary RF kernels with exhaustive block-sequence enumeration independent across events.
pmf=np.zeros(H+1);run=np.zeros(H+1);Ppat={}
for pat in itertools.product([0,1],repeat=H):
    prob=PI@prod([Lmean[i] if k else Jmean[i] for i,k in enumerate(pat)])@one
    explicit=0.
    for bs in itertools.product([0,1],repeat=H):
        explicit+=PI@prod([Lper[i][b] if k else Pevt-Lper[i][b] for i,(k,b) in enumerate(zip(pat,bs))])@one
    explicit/=2**H
    assert abs(prob-explicit)<1e-13
    Ppat[pat]=prob;pmf[sum(pat)]+=prob
    for r in range(1,H+1):
        if '1'*r in ''.join(map(str,pat)):run[r]+=prob
# direct PMF coefficient and run updates.
mass=np.zeros((H+1,2));mass[0]=PI
for l,j in zip(Lmean,Jmean):
    nxt=mass@j;nxt[1:]+=mass[:-1]@l;mass=nxt
assert np.max(abs(mass.sum(1)-pmf))<1e-13 and abs(pmf.sum()-1)<1e-13
for r in range(1,H+1):
    w=np.zeros((r,2));w[0]=PI;sumhits=0.
    for l,j in zip(Lmean,Jmean):
        sumhits+=w[-1]@l@one
        nxt=np.zeros_like(w);nxt[0]=w.sum(0)@j;nxt[1:]=w[:-1]@l;w=nxt
    assert abs(sumhits-run[r])<1e-13
print("H=5 event count/run vs 32 patterns ×32 independent event block sequences: pass, count total",pmf.sum())
# But ONE shared latent block across events cannot be averaged away in each event.
pall_independent=PI@prod(Lmean)@one
pall_shared=.5*sum(PI@prod([x[b] for x in Lper])@one for b in (0,1))
assert abs(pall_independent-pall_shared)>1e-4*max(pall_independent,pall_shared)
print("all 5 events miss, independent per-event blocks",pall_independent,"one shared block across events",pall_shared)
# End-state / next-start covariance exact, no sign proof.
for n in range(H-1):
    K=Lmean[n];M2=Lmean[n+1]
    f=M2@one;v=(PI@K)/PI
    ex=PI@K@M2@one-(PI@K@one)*(PI@M2@one)
    # L embeds propagation to next event boundary already; then gap=0 at that boundary.
    pred=p*(1-p)*np.diff(v)[0]*np.diff(f)[0]
    assert abs(ex-pred)<1e-13
print("event pair covariance identity with full event-boundary kernels: pass")
# Abstract proper Gaussian detector counterexample, noiseless correct bits.
# PSD added rank-one real covariance can increase success, despite larger noise.
N=300000
stdc=lambda shape:(rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
delta=.05;mu=delta*np.array([1,1j,-1]);direction=np.array([1.,0.,-1.])
z=mu+stdc((N,3));n=stdc((N,1));t=1e4
Z=z+np.sqrt(t)*n*direction
success=lambda x:np.all(np.imag(x[:,1:]*x[:,:-1].conj())>0,axis=1)
assert success(mu[None,:])[0]
assert np.min(np.linalg.eigvalsh(t*np.outer(direction,direction)))>-1e-9
s0=success(z);s1=success(Z)
assert s1.mean()-s0.mean()>.2
print(f"abstract Gaussian PSD counterexample N={N}: baseline success={s0.mean():.6g}, enlarged PSD covariance success={s1.mean():.6g} (noiseless both correct)")
# Old duplicate/response algebra conditional on arbitrary d,a; independent branch enumeration.
d=np.array([.2,.9,.35,.8]);a=np.array([.6,.3,.8,.7]);alpha=.5
pstates=np.array([1.,0.,0.]);D=0.;T=0.;A=0.
def exact_enum(d,a,alpha):
    zz={('U',0,0,0):1.}
    for ds,as_ in zip(d,a):
        out={}
        def put(o,pv):out[o]=out.get(o,0)+pv
        for (state,nt,nd,na),mass in zz.items():
            if state=='C':put((state,nt,nd,na),mass);continue
            for ok,pok in [(True,1-ds),(False,ds)]:
                g=1. if ok else alpha
                for gen,pg in [(True,g),(False,1-g)]:
                    for response,pa in [(True,1-as_),(False,as_)] if gen else [(False,1.)]:
                        delivered=state=='R' or ok
                        new='C' if delivered and response else 'R' if delivered else 'U'
                        put((new,nt+1,nd+(state=='R'),na+gen),mass*pok*pg*pa)
        zz=out
    return zz
for ds,as_ in zip(d,a):
    g=(1-ds)+alpha*ds
    M=np.array([[ds,(1-ds)*as_,(1-ds)*(1-as_)],[0,1-g*(1-as_),g*(1-as_)],[0,0,1]])
    D+=pstates[1];T+=pstates[:2].sum();A+=pstates[:2].sum()*g
    pstates=pstates@M
zz=exact_enum(d,a,alpha)
vals=[sum(v for (s,nt,nd,na),v in zz.items() if s=='U'),sum(v for (s,nt,nd,na),v in zz.items() if s!='C'),sum(nt*v for (s,nt,nd,na),v in zz.items()),sum(nd*v for (s,nt,nd,na),v in zz.items()),sum(na*v for (s,nt,nd,na),v in zz.items())]
assert np.max(abs(np.array(vals)-[pstates[0],pstates[:2].sum(),T,D,A]))<1e-13
print("original conditional ACK/duplicate algebra valid for arbitrary d,a given its residual/recognition assumptions",vals)
# Rare-event exact CP sample-size sanity.
e=1e-4
for C in [1,38]:
    tail=.05/(2*C);Nmin=math.ceil(math.log(tail)/math.log1p(-e))
    up=-math.expm1(math.log(tail)/Nmin)
    assert up<=e and -math.expm1(math.log(tail)/(Nmin-1))>e
    print("zero misses 95% two-sided simultaneous CP, comparisons",C,"min n for upper <=100 ppm",Nmin)
print("PASS independent Step 2 small-grid/path/latent-block/correlation/covariance/duplicate and CP validations.")
