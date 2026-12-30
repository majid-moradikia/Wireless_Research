"""Independent full chronological synthetic PER risk check; no actual BLE campaign results."""
import numpy as np
from scipy.special import expit
from verify_occupancy_kernel import weighted_kernel

def path_risk(p,tau,w,T,ds,n,seed):
    rng=np.random.default_rng(seed)
    rates=np.array([p/tau,(1-p)/tau])
    states=(rng.random(n)<p).astype(np.int8)
    ts=np.zeros(n)
    starts=T*np.arange(len(ds))
    occ=np.zeros((n,len(ds)))
    alive=np.arange(n)
    end_time=T*len(ds)
    while alive.size:
        rate=rates[states[alive]]
        begin=ts[alive]
        end=begin+np.divide(rng.exponential(size=alive.size),rate,out=np.full(alive.size,np.inf),where=rate>0)
        on=states[alive]==1
        inds_on=alive[on]
        overlap=np.maximum(0., np.minimum(end[on,None],starts[None,:]+w)-np.maximum(begin[on,None],starts[None,:]))
        occ[inds_on]+=overlap
        jump=end<end_time
        sz=alive[jump]
        ts[sz]=end[jump]
        states[sz]=1-states[sz]
        alive=sz
    u=np.clip(occ/w,0,1)
    conditional=np.prod(np.stack([d(u[:,s]) for s,d in enumerate(ds)],axis=1),axis=1)
    return np.mean(conditional),np.std(conditional,ddof=1)/np.sqrt(n)

def main():
    p=.1; w=.56; T=1.
    ds=[lambda u: expit(-6.+9.*u),lambda u: expit(-5.+6.*u),lambda u: expit(-7.+10.*u),lambda u: expit(-6.+9.*u)]
    for j,tau in enumerate([.25,2.,8.]):
        pi=np.array([1-p,p]); v=pi.copy(); ri=1.
        for d in ds:
            F,*_=weighted_kernel(p,tau,w,T,d)
            q=pi@F@np.ones(2); ri*=q
            v=v@F
        r=v.sum()
        m,se=path_risk(p,tau,w,T,ds,400000,54741+j)
        print(f"tau={tau:g} ms deterministic r={r:.9g}, MC={m:.9g}, se={se:.4g}, z={abs(r-m)/se:.3f}, independent={ri:.9g}, ratio={r/ri:.4g}")
        assert abs(r-m)<5*se
    print("PASS")
if __name__=='__main__': main()
