"""Independent offline validation using pinned nominal link and PER fixture; not a controller rerun."""
import pathlib, sys
import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import expit, logit
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'clarity_review_markov_kernel'))
from verify_occupancy_kernel import transition, occupancy_density
dpath=pathlib.Path(__file__).resolve().parent
rows=pd.read_csv(dpath/'20_channel_link_external_only.csv').query('activity_state=="ext_off_local_off"').sort_values('channel')
assert list(rows.channel)==list(range(37))
lut=pd.read_csv(dpath/'paper01_gfsk_per.csv').query('bit_block_length==560').sort_values('sinr_db')
snrs=lut.sinr_db.to_numpy(); logits=logit(lut.per_jeffreys.to_numpy())
S,N,J=[10**(rows[col].to_numpy()/10) for col in ('desired_data_dbm','noise_earbud_dbm','external_earbud_on_dbm')]
pi=np.array([.9,.1]); p=.1; w=.56; T=1.
def d(k,u):
    return expit(np.interp(10*np.log10(S[k]/(N[k]+J[k]*u)),snrs,logits))
def matrix(k,tau):
    a,b=p*w/tau,(1-p)*w/tau
    atoms=np.diag([d(k,0)*np.exp(-a), d(k,1)*np.exp(-b)])
    pts=[] if J[k]==0 else sorted(z for z in ((S[k]/10**(snrs/10)-N[k])/J[k]) if 0<z<1)
    X,e=quad_vec(lambda u: d(k,u)*occupancy_density(u,a,b),0,1,points=pts,epsabs=5e-13,epsrel=5e-13,limit=400)
    return (atoms+X)@transition(p,tau,T-w),e
def mc_paths(x,tau,n,rng):
    states=np.full(n,x,dtype=np.int8); ts=np.zeros(n); occ=np.zeros(n); alive=np.arange(n)
    rates=np.array([p,1-p])/tau
    while len(alive):
        hold=rng.exponential(size=len(alive))/rates[states[alive]]
        begin=ts[alive]; end=begin+hold
        occ[alive]+=np.where(states[alive]==1,np.maximum(0,np.minimum(end,w)-begin),0)
        sel=end<T; inds=alive[sel]; ts[inds]=end[sel]; states[inds]=1-states[inds]; alive=inds
    return np.clip(occ/w,0,1), states
def main():
    baseline=pd.read_csv(dpath/'20_marginal.csv').query('scenario=="external_only"').sort_values('channel').per_data.to_numpy()
    data=[]
    n=500000
    for j,tau in enumerate([.25,2.,8.]):
        f=np.asarray([matrix(k,tau)[0] for k in range(37)])
        err=max(matrix(k,tau)[1] for k in range(37))
        P=transition(p,tau,T)
        assert np.all(f>=-1e-14) and np.all(f<=P+1e-12)
        # Direct independent CTMC paths, not using existing bridge estimator.
        sim=np.zeros_like(f); se=np.zeros_like(f)
        rng=np.random.default_rng(691230+j)
        for x in (0,1):
            u,ends=mc_paths(x,tau,n,rng)
            for k in range(37):
                vals=d(k,u)
                for y in (0,1):
                    z=vals*(ends==y)
                    sim[k,x,y]=z.mean(); se[k,x,y]=z.std(ddof=1)/np.sqrt(n)
        zz=abs(f-sim)/np.maximum(se,1e-13)
        print(f'tau_ms={tau:g}; 37 channels, {n} paths/start, max abs MC diff={abs(f-sim).max():.7g}, max standardized diff={zz.max():.4g}, max reported quadrature error={err:.3g}')
        print('entries with >3 estimated SE:',(zz>3).sum(),'of',zz.size)
        qs=np.einsum('i,kij->k',pi,f)
        for k in range(37):
            data.append(dict(tau_ms=tau,channel=k,exact_marginal=qs[k],**{f'F{x}{y}':f[k,x,y] for x in (0,1) for y in (0,1)},**{f'MC{x}{y}':sim[k,x,y] for x in (0,1) for y in (0,1)}))
        if tau==2:
            print('nominal archived 512-bridge marginal comparison: max abs',abs(qs-baseline).max(),'mean abs',abs(qs-baseline).mean(),'channel max',np.argmax(abs(qs-baseline)))
            print('k=4 exact / archived',qs[4],baseline[4]);print('k=4 F\n',f[4]); print('k=11 exact / archived',qs[11],baseline[11])
            print('zero-coupled constant kernel max abs',max(np.max(abs(f[k]-d(k,0)*P)) for k in range(37) if J[k]==0))
    pd.DataFrame(data).to_csv(dpath/'analytic_actual_per_validation.csv',index=False)
if __name__=='__main__':main()
