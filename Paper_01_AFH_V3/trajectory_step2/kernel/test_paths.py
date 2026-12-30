"""Validate exact dynamic-support strata against independent uniformization
conditional sampler and exact conditional first/jump/occupation moments.
No receiver noise is involved in these path-law checks.
"""
from pathlib import Path
import csv,json,math,time
import numpy as np
from scipy.integrate import quad
from scipy.stats import poisson
from trajectory_kernel import conditional_paths,transition,stratum_weights,SUPPORT_US
HERE=Path(__file__).resolve().parent
P=.1;TAUS=[250.,2000.,8000.];N=16384;SEED=264891

def summarize(j,start):
    finite=np.isfinite(j)
    nn=finite.sum(axis=1)
    assert j.shape[1]>=1 and (nn>=1).all()
    assert np.all((~finite[:,1:])|(j[:,1:]>j[:,:-1]))
    # Occupancy for toggle times using alternating signed residual durations.
    sg=(-1.)**np.arange(j.shape[1])*(1-2*start)
    occ=start+np.sum(np.where(finite,1.-j/SUPPORT_US,0.)*sg,axis=1)
    assert np.min(occ)>-3e-15 and np.max(occ)<1+3e-15
    return np.column_stack([j[:,0]/SUPPORT_US,j[:,0]<=SUPPORT_US/2,
                            nn,occ])
def reference(n,x,s,tau,rng):
    """Uniformization, independent of exponential-hold probability code.
    Given dynamic endpoint, virtual Poisson count necessarily ≥1 if endpoint
    differs, else ≥2. Sample this truncated count using inverse survival,
    iid uniform ordered times, and transition thinning; reject other paths.
    This is exact conditioning in real arithmetic.
    """
    rates=np.array([P,1-P])/tau
    mu=max(rates);a=mu*SUPPORT_US; min_events=1 if x!=s else 2
    rem=n;parts=[];proposed=0
    while rem:
        m=max(256,4*rem)
        v=np.clip(rng.random(m),np.finfo(float).eps,np.nextafter(1.,0.))
        nn=poisson.isf(v*poisson.sf(min_events-1,a),a).astype(int)
        assert np.all(nn>=min_events)
        shape=(m,int(nn.max()))
        # Important: for different N, first N sorted times of a larger batch
        # are NOT ordered iid N uniform points. Generate and sort only N.
        t=np.where(np.arange(shape[1])[None,:]<nn[:,None],
                   rng.uniform(0,SUPPORT_US,shape),np.inf)
        t=np.sort(t,axis=1)
        st=np.full(m,x,dtype=np.uint8);actual=[]
        for j in range(t.shape[1]):
            move=(j<nn)&(rng.random(m)<rates[st]/mu)
            st^=move;actual.append(np.where(move,t[:,j],np.inf))
        jj=np.sort(np.stack(actual,axis=1),axis=1)
        ok=np.flatnonzero((st==s)&np.isfinite(jj[:,0]))[:rem]
        if len(ok):parts.append(summarize(jj[ok],x));rem-=len(ok)
        proposed+=m
    return np.vstack(parts),proposed

def moments(x,s,tau):
    T=SUPPORT_US; w=stratum_weights(x,P,tau)[1+s]
    rate=np.array([P,1-P])/tau
    pm=lambda t:transition(t,P,tau)
    f=lambda u:rate[x]*T*np.exp(-rate[x]*u*T)*pm((1-u)*T)[1-x,s]
    atom=np.exp(-rate[x]*T)*(x==s)
    o=lambda u:pm(u*T)[x,1]*pm((1-u)*T)[1,s]
    jump=lambda u:T*sum(pm(u*T)[x,j]*rate[j]*pm((1-u)*T)[1-j,s] for j in [0,1])
    mass=quad(f,0,1,epsabs=1e-13)[0]
    assert abs(mass-w)<2e-14
    # For small dynamic diagonal-ON weight, subtraction of atom for exact
    # dynamic occupation is stable at the reported scenarios.
    mean=np.array([quad(lambda u:u*f(u),0,1,epsabs=1e-13)[0]/w,
                   quad(f,0,.5,epsabs=1e-13)[0]/w,
                   quad(jump,0,1,epsabs=1e-13)[0]/w,
                   (quad(o,0,1,epsabs=1e-13)[0]-atom*(x==1))/w])
    # Ordered two-instant Markov semigroup integrals give second moments;
    # factorial jump moment N(N-1) counts two distinct marked transitions.
    occpair=lambda u,v:pm(u*T)[x,1]*pm((v-u)*T)[1,1]*pm((1-v)*T)[1,s]
    jumppair=lambda u,v:T*T*sum(pm(u*T)[x,i]*rate[i]*pm((v-u)*T)[1-i,j]*rate[j]*
                                     pm((1-v)*T)[1-j,s] for i in (0,1) for j in (0,1))
    integ=lambda fn:2*quad(lambda u:quad(lambda v:fn(u,v),u,1,epsabs=1e-13)[0],
                           0,1,epsabs=1e-13)[0]
    second=np.array([quad(lambda u:u*u*f(u),0,1,epsabs=1e-13)[0]/w,
                     mean[1],
                     integ(jumppair)/w+mean[2],
                     (integ(occpair)-atom*(x==1))/w])
    var=second-mean**2
    assert np.all(var>0),(x,s,tau,var)
    return mean,var
def main():
    t0=time.monotonic();rows=[];out=[]
    for tau in TAUS:
        for x in (0,1):
            for s in (0,1):
                rng1=np.random.default_rng(np.random.SeedSequence([SEED,int(tau),x,s,1]))
                rng2=np.random.default_rng(np.random.SeedSequence([SEED,int(tau),x,s,2]))
                pp=conditional_paths(N,x,s,P,tau,rng1)
                aa=summarize(pp.jumps,x)
                bb,nprop=reference(N,x,s,tau,rng2)
                tt,var=moments(x,s,tau)
                ma,mb=aa.mean(0),bb.mean(0)
                sa,sb=aa.std(0,ddof=1)/np.sqrt(N),bb.std(0,ddof=1)/np.sqrt(N)
                for k,lab in enumerate(['first_fraction','first_before_half','jump_count','busy_fraction']):
                    # Known conditional second moments prevent undefined
                    # studentized z for rare count distributions when every
                    # sample is at the minimum jump count.
                    exact_se=np.sqrt(var[k]/N)
                    z1=(ma[k]-tt[k])/exact_se
                    z2=(mb[k]-tt[k])/exact_se
                    diff=(ma[k]-mb[k])/(np.sqrt(2)*exact_se)
                    r=dict(tau_us=tau,start=x,support_end=s,stat=lab,n=N,
                         exact=tt[k],exact_variance=var[k],exact_se=exact_se,exponential_mean=ma[k],exponential_se=sa[k],
                         uniformization_mean=mb[k],uniformization_se=sb[k],
                         z_exponential=z1,z_uniformization=z2,z_difference=diff)
                    rows.append(r)
                out.append(dict(tau_us=tau,start=x,support_end=s,exponential_proposals=pp.proposed,
                    uniformization_proposals=nprop,max_actual_jump_count=int(aa[:,2].max())))
                print(tau,x,s,'max z',max(max(abs(r[key]) for key in ['z_exponential','z_uniformization','z_difference']) for r in rows[-4:]),
                      'proposals',pp.proposed,nprop,flush=True)
    with (HERE/'conditional_path_law_tests.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    maxz=float(max(abs(r[key]) for key in ['z_exponential','z_uniformization','z_difference'] for r in rows))
    ans=dict(seed=SEED,n_per_sampler_per_stratum=N,n_strata=12,independent_paths_per_sampler=12*N,
        moment_checks=len(rows),diagnostic_z_checks=3*len(rows),max_abs_z=maxz,
        passed=bool(maxz<5),strata=out,elapsed_s=time.monotonic()-t0,
        note='Prespecified |z|<5 moment diagnostic, not an exact simultaneous hypothesis test. Analytic first and second moments via Markov semigroup integrals; exact standard errors rather than undefined sample standard error for rare constant observed counts; independent Poisson uniformization reference.')
    (HERE/'conditional_path_law_summary.json').write_text(json.dumps(ans,indent=2)+'\n')
    print(json.dumps(ans,indent=2));assert ans['passed']
if __name__=='__main__':main()
