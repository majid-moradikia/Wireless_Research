"""Independent statistical and covariance validation for Step4 synthetic rare risk.

This does not run or configure the production direct waveform campaign.  The
independent tests check the mathematical equivalences used by its design.
"""
import csv
import json
import os
import sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import cholesky_banded
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'trajectory_step1/waveform')]
from trajectory_phy import (TrajectoryPHY, FS, B, SPS, FIR_LENGTH, BOUNDARIES,
                            MASK_SAMPLES, boundary_operator, project_noise)

ALPHA = .05
EPS = 1e-4
NSIM = 64_000


def upper(x, n, alpha=ALPHA):
    """Exact Clopper-Pearson upper confidence limit, scalar or array x."""
    x = np.asarray(x)
    assert n > 0 and np.all((x >= 0) & (x <= n))
    return np.where(x == n, 1., beta.ppf(1-alpha, x+1, n-x))


def cutoff(n, eps=EPS, alpha=ALPHA):
    # Inversion: U(x)<=(eps) iff CDF_{eps}(x)<=alpha.
    k = int(binom.ppf(alpha, n, eps))
    if binom.cdf(k,n,eps) > alpha:
        k -= 1
    assert k < 0 or float(upper(k,n,alpha)) <= eps + 1e-14
    assert k + 1 > n or float(upper(k+1,n,alpha)) >= eps - 1e-14
    return k


def cp_tests():
    rows=[]
    for n in [29956,30000,47437,48000,62956,64000,77535,80000]:
        k=cutoff(n)
        row=dict(N=n,largest_passing_count=k,
                 upper_limit_ppm_at_cutoff=float(upper(k,n)*1e6),
                 actual_type_I_at_100ppm=float(binom.cdf(k,n,EPS)),
                 power_p_5ppm=float(binom.cdf(k,n,5e-6)),
                 power_p_11ppm=float(binom.cdf(k,n,11e-6)),
                 power_p_15ppm=float(binom.cdf(k,n,15e-6)),
                 power_p_25ppm=float(binom.cdf(k,n,25e-6)),
                 power_p_50ppm=float(binom.cdf(k,n,50e-6)))
        rows.append(row)
    with (HERE/'rare_event_design_sizes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    px=np.unique(np.r_[np.geomspace(1e-9,1e-2,1000),EPS,11e-6])
    k=binom.ppf(ALPHA,NSIM,px).astype(np.int64)
    k-=binom.cdf(k,NSIM,px)>ALPHA
    errors=binom.cdf(k,NSIM,px)
    assert errors.max() <= ALPHA + 1e-14
    counts=np.arange(10)
    data=dict(n=NSIM,alpha=ALPHA,threshold=EPS,x_max_pass=cutoff(NSIM),
              cp_upper_ppm={int(x):float(upper(x,NSIM)*1e6) for x in counts},
              exact_type_I_at_threshold=float(binom.cdf(cutoff(NSIM),NSIM,EPS)),
              power_p_11ppm=float(binom.cdf(cutoff(NSIM),NSIM,11e-6)),
              numerical_max_noncoverage_on_grid=float(errors.max()),
              noncoverage_bound=ALPHA,sample_size_fixed=True)
    return data


def lower_band_cov(h, variance):
    """Independent 81-tap ×8-decimated FIR complex covariance, lower format."""
    tap=np.asarray(h[::-1],float)
    var=np.asarray(variance,float)
    assert var.shape==(MASK_SAMPLES,)
    bw=(len(tap)-1)//SPS
    result=np.zeros((bw+1,BOUNDARIES))
    for d in range(bw+1):
        n=d*SPS
        jj=np.arange(BOUNDARIES-d)
        ix=(jj[:,None]+d)*SPS + np.arange(len(tap)-n)[None,:]
        w=tap[n:]*tap[:len(tap)-n]
        result[d,jj]=(FS/B)*np.sum(var[ix]*w[None,:],axis=1)
    return result


def band_to_dense(ab, symmetric):
    mat=np.zeros((ab.shape[1],ab.shape[1]))
    for d,row in enumerate(ab):
        j=np.arange(len(row)-d)
        mat[j+d,j]=row[j]
        if symmetric and d:
            mat[j,j+d]=row[j]
    return mat


def apply_band(lb,x):
    out=np.zeros_like(x)
    for d,row in enumerate(lb):
        out[:,d:]+=x[:,:x.shape[1]-d]*row[:x.shape[1]-d]
    return out


def white(rg,shape):
    return (rg.standard_normal(shape)+1j*rg.standard_normal(shape))/np.sqrt(2)


def covariance_tests():
    rx=TrajectoryPHY()
    rg=np.random.default_rng(831040221)
    H=np.zeros((BOUNDARIES,MASK_SAMPLES))
    for j in range(BOUNDARIES):
        H[j,j*SPS:j*SPS+FIR_LENGTH]=rx.h[::-1]
    assert np.array_equal(H,boundary_operator(rx.h)), "independent FIR operator mismatch"

    # Independent analytic lower-band factor against direct selected-row overlap.
    inds=np.array([0,1,8,9,10,11,40,48,50,55,560])
    masks=[np.zeros(MASK_SAMPLES),np.ones(MASK_SAMPLES),
           np.r_[np.zeros(57),np.ones(2204),np.zeros(MASK_SAMPLES-57-2204)],
           np.r_[np.ones(400),np.zeros(700),np.ones(MASK_SAMPLES-1100)]]
    jamp=float(rx.jscale[np.argmax(rx.jscale)])
    errs=[]
    for m in masks:
        v=rx.nscale**2+jamp**2*m
        b=lower_band_cov(rx.h,v)
        C=band_to_dense(b,True)
        literal=(FS/B)*((H[inds]*v[None,:])@H[inds].T)
        e=np.max(np.abs(literal-C[np.ix_(inds,inds)]))
        assert np.allclose(literal,C[np.ix_(inds,inds)],atol=2e-15,rtol=2e-14)
        errs.append(float(e))
    b=lower_band_cov(rx.h,np.ones(MASK_SAMPLES))
    C=band_to_dense(b,True)
    lb=cholesky_banded(b,lower=True)
    L=band_to_dense(lb,False)
    max_reconstruction=float(np.max(np.abs(C-L@L.T)))
    assert max_reconstruction <= 2e-14
    u=white(rg,(20,BOUNDARIES))
    d=np.max(np.abs(apply_band(lb,u)-u@L.T)); assert d <= 2e-14
    # Conditional dynamic raw sum equivalence using same combined underlying drive.
    # This is a paired linear-algebra check, not the production noise seed.
    m=np.stack([masks[i%len(masks)] for i in range(16)]).astype(np.uint8)
    t,j=white(rg,m.shape),white(rg,m.shape)
    zt,_,zg=project_noise(t,j,m,rx.h,method="fft")
    legacy=rx.nscale*zt+jamp*zg
    drive=rx.nscale*t+jamp*m*j
    combined=np.empty_like(legacy)
    for a in range(len(m)):
        combined[a]=np.sqrt(FS/B)*(H@drive[a])
    e=np.max(abs(legacy-combined)); assert e <= 1e-12
    # The whitened combined noise has exactly the proper complex identity law;
    # numerical reconstruction checks the deterministic transformation itself.
    sig=np.sqrt(rx.nscale**2+jamp**2*m)
    transformed=drive/sig
    reconstruct=np.max(abs(transformed*sig-drive));assert reconstruct<=1e-14
    # Simulate proper Gaussian atom boundary draws in small batches and verify
    # averaged second moments only for fixed selected neighboring rows.
    sel=np.array([10,11,12,18,20,21]); n=32768
    est=np.zeros((len(sel),len(sel)),complex);pseudo=np.zeros_like(est);sums=np.zeros(len(sel),complex)
    for off in range(0,n,512):
        u=white(rg,(512,BOUNDARIES))
        sample=apply_band(lb,u)[:,sel]
        sums+=sample.sum(0)
        est+=sample.T@sample.conj()
        pseudo+=sample.T@sample
    est/=n;pseudo/=n
    expected=C[np.ix_(sel,sel)]
    norm=np.sqrt(np.outer(np.diag(expected),np.diag(expected)))
    cov_standardized_max=float(np.max(abs(est-expected)/norm*np.sqrt(n)))
    pseudo_standardized_max=float(np.max(abs(pseudo)/norm*np.sqrt(n)))
    mean_z=float(np.max(abs(sums/n)/np.sqrt(np.diag(expected))*np.sqrt(n)))
    # Diagnostic tolerance, generous for multiple jointly sampled moments.
    assert cov_standardized_max < 6.5 and pseudo_standardized_max < 6.5 and mean_z < 6.5
    return dict(mask_count=len(masks),bandwidth=int(lb.shape[0]-1),support_samples=MASK_SAMPLES,
                selected_dense_cov_max_abs_errors=errs,
                atom_cholesky_max_abs_error=max_reconstruction,
                atom_band_matvec_max_abs_error=float(d),
                combined_raw_vs_legacy_fft_max_abs_error=float(e),
                combined_drive_reconstruction_abs_error=float(reconstruct),
                atom_gaussian_trials=n,cov_standardized_max=cov_standardized_max,
                pseudo_cov_standardized_max=pseudo_standardized_max,mean_z_max=mean_z)


def pruning_tests():
    """Small exact synthetic joint model with shared latent B and stationary RF."""
    rg=np.random.default_rng(62782)
    pi=np.array([.9,.1])
    P=np.ones((2,1))*pi + np.exp(-0.125)*(np.eye(2)-np.ones((2,1))*pi)
    n=200_000
    # Three uniformly drawn offered-position types, two equally weighted payload
    # types and two traffic states. Each slot failure probability is explicit.
    q=np.array([
        [[.42,.65],[.25,.82]],[[.12,.89],[.45,.23]],[[.55,.77],[.13,.43]],
    ]) # position,payload,start_state
    exact=0.
    for a in range(3):
        for b in range(2):
            F=np.diag(q[a,b])@P
            exact+=pi@np.linalg.matrix_power(F,4)@np.ones(2)/6
    a=rg.integers(3,size=n);b=rg.integers(2,size=n)
    x=np.zeros((n,4),np.uint8);x[:,0]=rg.random(n)<.1
    for s in range(1,4):
        x[:,s]=rg.random(n)<P[x[:,s-1],1]
    u=rg.random((n,4));fail=u<q[a[:,None],b[:,None],x]
    full=fail.all(1)
    # Evaluate only those that have failed all previous attempts.
    remain=np.arange(n)
    for s in range(4):
        remain=remain[u[remain,s]<q[a[remain],b[remain],x[remain,s]]]
    pruned=np.zeros(n,bool);pruned[remain]=True
    assert np.array_equal(pruned,full)
    empirical=full.mean()
    z=(empirical-exact)/np.sqrt(exact*(1-exact)/n)
    assert abs(z)<5
    return dict(n=n,exact=exact,empirical=float(empirical),z=float(z),
                full_count=int(full.sum()),pruned_count=int(pruned.sum()),exact_pairwise_parity=True)


def main():
    data={"exact_binomial_design":cp_tests(),"covariance_shortcut":covariance_tests(),
          "synthetic_pruning":pruning_tests()}
    (HERE/'rare_event_exact_design_checks.json').write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))
if __name__=="__main__":
    main()
