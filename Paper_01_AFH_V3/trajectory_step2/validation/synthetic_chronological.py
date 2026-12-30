#!/usr/bin/env python3
"""Independent direct-event validation of trajectory-conditioned failure kernel.

Deliberate synthetic probability oracle, NOT numerical GFSK/PHY results.
Exact transfer-matrix entries are computed by summing the selected state
observations inside shifted support. Direct experiments instead simulate
entire continuous exponential-hold event paths once, independent uniform
errors and shared vs iid abstract block labels.
"""
from pathlib import Path
import sys,itertools,math
import numpy as np,pandas as pd
from scipy.stats import beta
from scipy.special import expit

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"trajectory_step1/ctmc"))
sys.path.insert(0,str(WORK/"review_gate/simulation/Paper_01_AFH/src"))
from ctmc_paths import sample_batch
from afh.interference import transition
P=.1; PI=np.array([1-P,P]);T=1000.;M=4
# State times are within one shifted support [0,570] including shifted start.
OBS=np.array([0.,80.,280.,570.])
N=250000
TAUS=(250.,2000.,8000.)
SEQS=((0,4,9,14),(14,9,4,0),(4,4,4,4))
BLOCKS=(0,1)
WEIGHTS=np.array([.5,.5])
# Nonmonotone timing/ordering dependence, arbitrary high/low synthetic
# block difficulty. Arbitrary constants make true joint losses measurable.
PAR={0:-1.1,4:-1.8,9:-.9,14:-.5}

def oracle(k,obs,b):
    """Probability conditioned on observed chronological states and block.
    Block dependence is common but noise draws are independent at attempts.
    Includes endpoint/start-dependent signed state weights (can be nonmonotone
    and same mean occupancy can have different error probability). No claims
    of actual receiver monotonicity or calibration.
    """
    s=np.asarray(obs,float); b=np.asarray(b,float)
    return expit(PAR[k]+1.6*s[...,0]+2.1*s[...,1]-.85*s[...,2]+.9*s[...,3]+
            .95*s[...,1]*(1-s[...,2])+2.2*b-.6*b*s[...,0]+.45*(k==4)*s[...,3])

def matrices(k,b,tau):
    """Sum exact 2^3 intermediate states and remaining endpoint transition."""
    F=np.zeros((2,2))
    for x in (0,1):
        for seq in itertools.product((0,1),repeat=len(OBS)-1):
            z=(x,*seq)
            w=math.prod(transition(P,tau,d)[i,j] for d,i,j in zip(np.diff(OBS),z[:-1],z[1:]))
            F[x]+=w*oracle(k,z,b)*transition(P,tau,T-OBS[-1])[z[-1]]
    assert (F>=0).all() and (F<=transition(P,tau,T)+1e-15).all()
    return F

def prod(Fs): 
    out=PI.copy()
    for F in Fs:out=out@F
    return out

def cp(k,n,alpha=.05):
    return (0. if k==0 else beta.ppf(alpha/2,k,n-k+1),1. if k==n else beta.ppf(1-alpha/2,k+1,n-k))
def approx_mean_ci(x):
    n=len(x);m=x.mean();se=x.std(ddof=1)/np.sqrt(n)
    return m,m-1.96*se,m+1.96*se,se

def compare(tau,seq,mode,states,y,b_shared,b_iid,uniforms,mat):
    if mode=="shared":
        post=sum(WEIGHTS[b]*prod([mat[k,b] for k in seq]) for b in BLOCKS)
        labels=np.broadcast_to(b_shared[:,None],(len(states),M))
    elif mode=="iid":
        post=prod([sum(WEIGHTS[b]*mat[k,b] for b in BLOCKS) for k in seq])
        labels=b_iid
    elif mode=="fixed0":
        post=prod([mat[k,0] for k in seq])
        labels=np.zeros((len(states),M),int)
    elif mode=="fixed1":
        post=prod([mat[k,1] for k in seq])
        labels=np.ones((len(states),M),int)
    else:raise ValueError(mode)
    # Direct continuous paths were simulated through all shifted intervals;
    # do NOT reinitialize X at every attempt.
    probs=np.array([oracle(k,states[:,i,:],labels[:,i]) for i,k in enumerate(seq)]).T
    assert probs.shape==(len(states),M)
    expect_per_path=probs.prod(axis=1)
    failed=(uniforms<probs).all(axis=1)
    r=post.sum(); c=failed.sum(); n=len(failed); obs=c/n
    lo,hi=cp(c,n);m,ml,mh,se=approx_mean_ci(expect_per_path)
    # Strict statistical regression uses 5.5 sigma, NOT requiring each 95%
    # marginal CI to include truth across many dependent comparisons.
    z=(obs-r)/np.sqrt(r*(1-r)/n)
    assert abs(z)<5.5
    assert abs((m-r)/se)<5.5
    erows=[]
    for k in (0,1):
        h=(failed&(y==k)).sum();l,u=cp(h,n)
        pred=post[k]; zz=(h/n-pred)/np.sqrt(pred*(1-pred)/n)
        assert abs(zz)<5.5
        erows.append(dict(tau_us=tau,sequence="-".join(map(str,seq)),law=mode,end=k,n=n,
             matrix_joint=pred,direct_joint=h/n,ci95_lo=l,ci95_hi=u,z=zz,truth_within95=bool(l<=pred<=u)))
    return dict(tau_us=tau,sequence="-".join(map(str,seq)),law=mode,n=n,matrix_risk=r,direct_failure_count=c,
         direct_risk=obs,direct_ci95_lo=lo,direct_ci95_hi=hi,direct_z=z,truth_within95=bool(lo<=r<=hi),
         path_conditional_product_mean=m,path_ci95_approx_lo=ml,path_ci95_approx_hi=mh,path_z=(m-r)/se),erows
def main():
    rows=[];erows=[];compare_law=[]
    for tau in TAUS:
        mat={(k,b):matrices(k,b,tau) for k,b in itertools.product(PAR,BLOCKS)}
        rng=np.random.default_rng(np.random.SeedSequence([773921,int(tau),1]))
        # True stationary prior: random independently per event, no conditioning
        # on previous event's observed failures.
        prior=rng.random(N)<P
        s=np.empty((N,M,len(OBS)),np.int8);end=np.empty(N,np.int8)
        # sample_batch supports a fixed start; split by random prior then keep
        # exact continuous trajectories through 4 successive intervals.
        origin=(np.arange(M)*T)[:,None]+OBS
        for x in (0,1):
            mask=(prior==x);n=mask.sum()
            tr=sample_batch(n,P,tau,x,np.random.default_rng(np.random.SeedSequence([773921,int(tau),x,11])),
                          horizon_us=M*T,backward_us=0.)
            s[mask]=tr.states(origin.ravel()).reshape(n,M,len(OBS)).astype(np.int8)
            end[mask]=tr.end(M*T)
        assert np.array_equal(s[:,0,0],prior.astype(np.int8))
        rng2=np.random.default_rng(np.random.SeedSequence([773921,int(tau),2]))
        bsh=rng2.integers(0,2,N);bi=rng2.integers(0,2,(N,M));unif=rng2.random((N,M))
        for seq in SEQS:
            for law in ("fixed0","fixed1","shared","iid"):
                r,e=compare(tau,seq,law,s,end,bsh,bi,unif,mat)
                rows.append(r);erows.extend(e)
            ss=rows[-2]; ii=rows[-1]
            # A shared-block model evaluated via mean F per hop is in general
            # the IID block model. For equal channel sequence, Jensen gap is
            # not generally a simple scalar Jensen statement (matrix products
            # may not commute). Here the exact numbers are computed.
            compare_law.append(dict(tau_us=tau,sequence="-".join(map(str,seq)),
                shared_matrix=ss["matrix_risk"],iid_matrix=ii["matrix_risk"],
                incorrect_shared_product_of_bit_marginals=ii["matrix_risk"],gap=ss["matrix_risk"]-ii["matrix_risk"]))
        print(f"tau={tau:g}us: direct full-event shifted CTMC {N} stationary events complete",flush=True)
    d=pd.DataFrame(rows);e=pd.DataFrame(erows);c=pd.DataFrame(compare_law)
    d.to_csv(HERE/"synthetic_direct_vs_matrix.csv",index=False,float_format="%.17g")
    e.to_csv(HERE/"synthetic_endpoint_joint.csv",index=False,float_format="%.17g")
    c.to_csv(HERE/"synthetic_shared_vs_iid.csv",index=False,float_format="%.17g")
    print(d[["tau_us","sequence","law","matrix_risk","direct_risk","direct_ci95_lo","direct_ci95_hi","direct_z","path_z"]].to_string(index=False,float_format=lambda v:f"{v:.7g}"))
    print("\nShared vs IID (the latter is the erroneous shared-block estimator if one averages F before the product):")
    print(c.to_string(index=False,float_format=lambda v:f"{v:.7g}"))
    print("Max |z| observed:",abs(d.direct_z).max(),"conditional mean:",abs(d.path_z).max(),"terminal:",abs(e.z).max())
    print("PASS generalized chronological transfer identity in independent full-event simulations. Explicitly synthetic oracle, not GFSK calibration.")
if __name__=="__main__":main()
