"""Standalone deterministic occupancy law check. PER function is synthetic only."""
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import i0e, i1e, expit


def transition(p,tau,t):
    u = -np.expm1(-t/tau)
    return np.array([[1-p*u,p*u],[(1-p)*u,1-(1-p)*u]])


def occupancy_density(u,a,b):
    """Joint density of normalized ON occupation and endpoint, indexed initial/end state."""
    root=np.sqrt(a*b*u*(1-u))
    t=2*root
    # Combine exp(t) from Bessel with path waiting factor; exponent <= 0 by AM-GM.
    exponent=-(np.sqrt(a*(1-u))-np.sqrt(b*u))**2
    e=np.exp(exponent)
    ratio=i1e(t)/t if t>0 else .5
    return e*np.array([[2*a*b*(1-u)*ratio,a*i0e(t)],[b*i0e(t),2*a*b*u*ratio]])


def weighted_kernel(p,tau,w,T,d):
    """Marginalize unobserved occupancy and final DATA-window state; propagate idle remainder."""
    assert 0<w<=T and 0<=p<=1 and tau>0
    a,b=p*w/tau,(1-p)*w/tau
    mass=np.diag([d(0.)*np.exp(-a),d(1.)*np.exp(-b)])
    cont,err=quad_vec(lambda u: d(u)*occupancy_density(u,a,b),0.,1.,epsabs=2e-13,epsrel=2e-13,limit=400)
    G=mass+cont
    return G @ transition(p,tau,T-w),G,err


def mc_kernel(p,tau,w,T,d,n,seed):
    """Direct independent simulated exponential holding times starting in each state."""
    rng=np.random.default_rng(seed)
    rates=np.array([p/tau,(1-p)/tau])
    F=np.empty((2,2)); se=np.empty((2,2))
    for x in (0,1):
        states=np.full(n,x,dtype=np.int8)
        ts=np.zeros(n)
        occ=np.zeros(n)
        alive=np.arange(n)
        while alive.size:
            rate=rates[states[alive]]
            hold=np.divide(rng.exponential(size=alive.size),rate,out=np.full(alive.size,np.inf),where=rate>0)
            begin=ts[alive]
            end=begin+hold
            occ[alive]+=np.where(states[alive]==1,np.maximum(0.,np.minimum(w,end)-begin),0.)
            jump=end<T
            inds=alive[jump]
            ts[inds]=end[jump]
            states[inds]=1-states[inds]
            alive=inds
        weights=d(np.clip(occ/w,0,1))
        for y in (0,1):
            z=weights*(states==y)
            F[x,y]=np.mean(z)
            se[x,y]=np.std(z,ddof=1)/np.sqrt(n)
    return F,se


def main():
    w,T=.56,1.0 # illustrative ms, original nominal DATA and subevent durations
    params=[(0.1,.25),(0.1,2.),(0.1,8.),(.9,.25),(.5,.01),(0.,2.),(1.,2.),(.1,1.e8)]
    print("Unit/constant/linear-weight identities: p,tau,max matrix abs errors, max linear row-sum error")
    for p,tau in params:
        P=transition(p,tau,T)
        F1,_,_=weighted_kernel(p,tau,w,T,lambda u: 1.)
        F0,_,_=weighted_kernel(p,tau,w,T,lambda u: 0.)
        Fc,_,_=weighted_kernel(p,tau,w,T,lambda u: .37)
        Fu,_,_=weighted_kernel(p,tau,w,T,lambda u: u)
        expected_u = p+(np.array([0.,1.])-p)*(-np.expm1(-w/tau))/(w/tau)
        errors=np.array([np.max(abs(F1-P)),np.max(abs(F0)),np.max(abs(Fc-.37*P)),np.max(abs(Fu.sum(axis=1)-expected_u))])
        print(f"{p:>4g} {tau:>10g} "+' '.join(f'{e:.3e}' for e in errors))
        assert errors.max()<2e-11
    # Synthetic PER for numerical verification only, not hardware or campaign data.
    d=lambda u: expit(-6.+9.*u)
    print("\nSynthetic monotone PER, direct unconditional CTMC Monte Carlo (N=250000 per start state)")
    for j,(p,tau) in enumerate([(0.1,.25),(0.1,2.),(0.1,8.),(.9,.25),(0.,2.),(1.,2.)]):
        F,G,_=weighted_kernel(p,tau,w,T,d)
        M,se=mc_kernel(p,tau,w,T,d,250000,20261229+j)
        z=abs(F-M)/np.maximum(se,2.e-13) # roundoff floor for deterministic absorbing-state entries
        print(f"p={p:g} tau={tau:g} ms max|diff|={np.max(abs(F-M)):.4e} max|z|={np.max(z):.3f}")
        print("F deterministic",np.array2string(F,precision=8),"\nF MC",np.array2string(M,precision=8))
        assert np.max(z)<5.
        assert np.all(F>=0) and np.all(F.sum(axis=1)<=1.+1.e-12)
    print("PASS")

if __name__=='__main__':
    main()
