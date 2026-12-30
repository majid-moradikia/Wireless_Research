"""Private algebraic synthetic verification, not original PHY/campaign results."""
import numpy as np

def rec(d,a,alpha):
    S=len(d)
    U=np.zeros(S+1);R=U.copy();h=U.copy(); U[0]=1
    g=1-d+alpha*d; c=1-g*(1-a)
    for s in range(S):
        U[s+1]=U[s]*d[s]
        R[s+1]=U[s]*(1-d[s])*a[s]+R[s]*c[s]
        h[s+1]=c[s]*h[s]+R[s]*d[s]*(1-a[s])
    b=U[:-1]*(1-d)*a
    closed=np.array([sum(b[j]*np.prod(c[j+1:s]) for j in range(s)) for s in range(S+1)])
    D=R[:-1].sum(); A=np.sum((U[:-1]+R[:-1])*g)
    return U,R,h,c,b,D,A,closed

rng=np.random.default_rng(20261229)
max_rerr=max_deriv=0.
for i in range(400):
    S=int(rng.integers(2,8));d=rng.uniform(size=S);a=rng.uniform(size=S);alpha=rng.uniform(.01,.99)
    U,R,h,c,b,D,A,closed=rec(d,a,alpha)
    max_rerr=max(max_rerr,np.max(abs(R-closed)))
    eps=1e-5
    U1,R1,*rest=rec(d,a,alpha+eps)
    U0,R0,*rest=rec(d,a,alpha-eps)
    max_deriv=max(max_deriv,np.max(np.abs((R1-R0)/(2*eps)+h)))
    assert (R1<=R0+1e-13).all() and (h>=0).all()
    assert (R1+R0-2*R>=-1e-13).all() # convexity
    assert b[:-1].sum()<=D+1e-14 and D<=np.sum(np.arange(S-1,0,-1)*b[:-1])+1e-14
    ell=int(rng.integers(S)); pert=np.zeros(S);pert[ell]=eps
    Rp=rec(d,a+pert,alpha)[1];Rm=rec(d,a-pert,alpha)[1]
    grad=np.zeros(S+1)
    grad[ell+1:]=[(U[ell]*(1-d[ell])+R[ell]*(1-d[ell]+alpha*d[ell]))*np.prod(c[ell+1:s]) for s in range(ell+1,S+1)]
    assert np.allclose((Rp-Rm)/(2*eps),grad,atol=1e-8)
assert max_rerr<1e-13 and max_deriv<1e-8
exd=np.array([0.,1.,0.,0.]);exa=np.array([1.,0.,1.,1.])
print('PASS 400 random conditional sequences S=2..7; max decomposition error',max_rerr,'max alpha derivative finite-difference error',max_deriv)
print('response count counterexample alpha=0,1:',rec(exd,exa,0)[6],rec(exd,exa,1)[6])
