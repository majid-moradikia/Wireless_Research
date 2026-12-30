#!/usr/bin/env python3
"""Actual CTMC-path paired waveform validation, fixed nominal RF and timing.

Each path is an exact independent trajectory conditioned on the assigned
boundary state X(0). No placement templates or normalization. Across waveform
variants and channel comparisons the same guarded bits and thermal/external
white-noise draws are used, with independent random streams across paths and
start/tau groups. Estimation uses only these independent packet trials.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.stats import beta
from ctmc_paths import *
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"waveform"))
sys.path.insert(0,str(WORK/"review_gate/simulation/Paper_01_AFH/src"))
from trajectory_phy import TrajectoryPHY
from afh.interference import transition
P=.1
TAUS=(250.,2000.,8000.)
CHANNELS=(0,1,4,9,14,29)
VARIANTS=("gated","average","energy_matched_average","scalar_average")
PAIRS=(("gated","average"),("gated","energy_matched_average"),("average","scalar_average"),("gated","scalar_average"))
PATH_SEED=726381
PHY_SEED=281740

@lru_cache(None)
def cp(e,n,alpha=.05):
    if not n:return (np.nan,np.nan)
    return (0. if e==0 else float(beta.ppf(alpha/2,e,n-e+1)),
            1. if e==n else float(beta.ppf(1-alpha/2,e+1,n-e)))
def paired(a,b,alpha=.05):
    """Conservative pointwise interval from 2 CP discordant intervals."""
    n=len(a)
    if not n:return np.nan,np.nan,np.nan,0,0
    w=int(np.sum(a&~b));z=int(np.sum(~a&b))
    wl,wh=cp(w,n,alpha/2);zl,zh=cp(z,n,alpha/2)
    return (w-z)/n,wl-zh,wh-zl,w,z

def pack_hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rows_for_group(tau,x,channels,u,u_sample,u_adm,end,jD,jT,results):
    n=len(u);rows=[];pairs=[];kern=[];stats=[]
    masks={"all":np.ones(n,bool),"end0":end==0,"end1":end==1,
           "D_no_jump":jD==0,"D_one_jump":jD==1,"D_multi_jump":jD>=2}
    def val(m):return float(np.mean(m)) if len(m) else np.nan
    for label,mask in masks.items():
        n_s=int(mask.sum())
        stats.append(dict(tau_us=tau,start=x,stratum=label,n=n_s,mean_U=val(u[mask]),
             mean_sampled_U=val(u_sample[mask]),mean_admitted_fraction=val(u_adm[mask]),
             max_abs_sample_error=float(np.max(abs(u-u_sample)[mask])) if n_s else np.nan,
             max_abs_admitted_vs_exact_U=float(np.max(abs(u-u_adm)[mask])) if n_s else np.nan,
             mean_DATA_jumps=val(jD[mask]),mean_subevent_jumps=val(jT[mask])))
        for j,k in enumerate(channels):
            for v in VARIANTS:
                e=int(results[v][mask,j].sum());lo,hi=cp(e,n_s)
                rows.append(dict(tau_us=tau,start=x,stratum=label,channel=k,variant=v,n=n_s,errors=e,
                     per=e/n_s if n_s else np.nan,ci95_lo=lo,ci95_hi=hi))
            for a,b in PAIRS:
                d,lo,hi,w,z=paired(results[a][mask,j],results[b][mask,j])
                pairs.append(dict(tau_us=tau,start=x,stratum=label,channel=k,variant_a=a,variant_b=b,
                    n=n_s,difference=d,pointwise_ci95_lo=lo,pointwise_ci95_hi=hi,
                    worse_a=w,better_a=z))
    # Kernel entries estimated from joint error+endpoint event *not* naïve
    # conditional error with wrong endpoint weighting. Also supply exact Pxy
    # times conditional empirical q as secondary estimator; small end strata
    # explicitly produce wide uncertainty, especially tau=8ms x=0,y=1.
    for y in (0,1):
        endmask=end==y;ny=int(endmask.sum());tp=transition(P,tau,T_US)[x,y]
        for j,k in enumerate(channels):
            for v in VARIANTS:
                e=int((results[v][:,j]&endmask).sum());lo,hi=cp(e,n);cl,ch=cp(e,ny)
                kern.append(dict(tau_us=tau,start=x,end=y,channel=k,variant=v,n_start=n,n_end=ny,
                     joint_fail_count=e,F_joint_estimate=e/n,F_ci95_lo=lo,F_ci95_hi=hi,
                     exact_Pxy=tp,Pxy_empirical=ny/n,F_conditional_P_times_estimate=tp*e/ny if ny else np.nan,
                     F_conditional_P_times_ci95_lo=tp*cl,F_conditional_P_times_ci95_hi=tp*ch))
            for a,b in PAIRS[:2]:
                d,lo,hi,w,z=paired(results[a][:,j]&endmask,results[b][:,j]&endmask)
                # paired comparison estimates delta_F, not delta conditional on end
                kern.append(dict(tau_us=tau,start=x,end=y,channel=k,variant=a+"_minus_"+b,n_start=n,n_end=ny,
                     joint_fail_count=w-z,F_joint_estimate=d,F_ci95_lo=lo,F_ci95_hi=hi,exact_Pxy=tp,
                     Pxy_empirical=ny/n))
    return rows,pairs,kern,stats

def stationary_rows(tau,channels,group0,group1):
    """Stratified stationary mean: .9*conditional start0 + .1*start1."""
    out=[];diffs=[]
    weights=(1-P,P)
    for j,k in enumerate(channels):
        for v in VARIANTS:
            es=[int(g[v][:,j].sum()) for g in [group0,group1]]
            ns=[len(g[v]) for g in [group0,group1]]
            # CP at each start with alpha/2 => at least 95% combined coverage.
            cis=np.array([cp(e,n,.025) for e,n in zip(es,ns)])
            m=float(np.dot(weights,np.array(es)/ns))
            lo,hi=np.array(weights)@cis
            out.append(dict(tau_us=tau,channel=k,variant=v,n_start0=ns[0],n_start1=ns[1],
                 errors0=es[0],errors1=es[1],stationary_per=m,stationary_ci95_lo=lo,stationary_ci95_hi=hi))
        for a,b in PAIRS:
            dlh=[paired(g[a][:,j],g[b][:,j],.025) for g in [group0,group1]]
            d,lo,hi=np.array(weights)@np.asarray(dlh)[:,:3]
            diffs.append(dict(tau_us=tau,channel=k,variant_a=a,variant_b=b,difference=d,
                pointwise_stratified_ci95_lo=lo,pointwise_stratified_ci95_hi=hi,
                worse0=dlh[0][3],better0=dlh[0][4],worse1=dlh[1][3],better1=dlh[1][4]))
    return out,diffs

def csv(name,rows,out):
    pd.DataFrame(rows).to_csv(out/name,index=False,float_format="%.17g")

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--n",type=int,default=2048)
    arg.add_argument("--batch",type=int,default=64)
    arg.add_argument("--out",type=Path,default=HERE)
    a=arg.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    n=a.n;radio=TrajectoryPHY()
    counts=[];pairs=[];kernels=[];pathstats=[];sta=[];stad=[];meta=[]
    t0=time.monotonic()
    for tau in TAUS:
        value=[]
        for x in (0,1):
            tr=draw_group(n,P,tau,x,PATH_SEED)
            u=tr.overlap();end=tr.end();jD=tr.n_jumps(W_US);jT=tr.n_jumps(T_US)
            lattice=tr.lattice_overlap()
            mask=tr.states()
            assert mask.shape==(n,4561) and (mask[:,40]==x).all()
            np.testing.assert_allclose(mask[:,40:4520].mean(1),lattice,rtol=0,atol=2e-15)
            assert np.max(abs(lattice-u)-jD/DATA_TICKS)<2e-14
            rng=np.random.default_rng(np.random.SeedSequence([PHY_SEED,int(tau),x,42]))
            # Actual trajectory with same bit/noise draws, no gate rescaling.
            result=radio.simulate_path_grid(mask,list(CHANNELS),rng,occupancy=u,batch_size=a.batch)
            for v in VARIANTS:
                assert result[v].shape==(n,len(CHANNELS)) and result[v].dtype==bool
            np.testing.assert_allclose(result["sampled_fraction"],lattice,atol=2e-15,rtol=0)
            np.testing.assert_array_equal(result["occupancy_fraction"],u)
            admit=result["admitted_fraction"]
            assert (admit>=0).all() and (admit<=1).all()
            # For channels 14,29 external nominal admitted power is exactly
            # zero; gated/avg/energy avg must have identical outcomes.
            for k in (14,29):
                j=CHANNELS.index(k)
                assert radio.jscale[k]==0
                np.testing.assert_array_equal(result["gated"][:,j],result["average"][:,j])
                np.testing.assert_array_equal(result["gated"][:,j],result["energy_matched_average"][:,j])
            pure=((~mask.any(1)) & (u==0.)) | (mask.all(1) & (u==1.))
            # Constant guard+packet plus constant exact U includes same values throughout all FIR taps; do not equate a sub-sample excursion with truly constant path.
            np.testing.assert_array_equal(result["gated"][pure],result["average"][pure])
            np.testing.assert_array_equal(result["gated"][pure],result["energy_matched_average"][pure])
            # Save exact variable jump positions + raw errors, no duplicate masks/waveforms.
            destination=out/f"ctmc_tau{int(tau)}_x{x}.npz"
            np.savez_compressed(destination,
               forward_jumps_us=tr.forward_jumps_us,backward_distances_us=tr.backward_distances_us,
               exact_U=u,sampled_U=lattice,admitted_fraction=admit,end=end,DATA_jumps=jD,
               subevent_jumps=jT,channels=np.array(CHANNELS),**{v:result[v] for v in VARIANTS})
            rs,ps,ks,ss=rows_for_group(tau,x,CHANNELS,u,lattice,admit,end,jD,jT,result)
            counts+=rs;pairs+=ps;kernels+=ks;pathstats+=ss;value.append(result)
            meta.append(dict(tau_us=tau,start=x,raw_file=destination.name,sha256=pack_hash(destination),
                 exact_path_seed=[PATH_SEED,int(round(tau*1000)),x,11,12],
                 waveform_seed=[PHY_SEED,int(tau),x,42],waveform_metadata=result["metadata"]))
            # Checkpoint all completed groups. This is durable, not a
            # reconstruction of a partially run later group.
            csv("conditional_per.csv",counts,out);csv("paired_per_differences.csv",pairs,out)
            csv("endpoint_kernel.csv",kernels,out);csv("waveform_path_stats.csv",pathstats,out)
            print(f"PASS tau={tau:g}us start={x} N={n} end_ON={end.sum()} multi_DATA={(jD>=2).sum()} "
                  f"mean_U={u.mean():.7f} max(|U-admitted|)={max(abs(u-admit)):.7g} constant_mask={pure.sum()} elapsed={time.monotonic()-t0:.2f}s",flush=True)
        sr,sd=stationary_rows(tau,CHANNELS,*value);sta+=sr;stad+=sd
        csv("stationary_per.csv",sta,out);csv("stationary_paired_differences.csv",stad,out)
        print(pd.DataFrame(sd).query("variant_a=='gated' and variant_b=='average'").to_string(index=False,float_format=lambda v:f"{v:.7g}"),flush=True)
        (out/"path_waveform_provenance.json").write_text(json.dumps(dict(n=n,channels=CHANNELS,p=P,
           tau_us=TAUS,groups=meta,scope="Exploratory actual continuous CTMC Gaussian-equivalent external interference under frozen nominal link; NOT hardware/full AFH or phase/codec replay",
           pairing="same guarded bits, thermal/external white draws, desired multipath per actual trajectory and across compared channels; RNG independent groups; no gate or energy normalization of actual interference.",
           confidence="pointwise Clopper-Pearson; paired difference via Bonferroni two discordant binomial CP; stratified weighted prior (0.9,0.1), extra alpha split for two start strata; no simultaneous claim across channels/cases.",
           ctmc_inputs={"forward_duration_us":T_US,"DATA_window_us":W_US,"prefilter_mask_sample_rate_mhz":FS_MHZ,
                        "mask_t0_us":-GUARD_US,"mask_tend_us":W_US+GUARD_US}),indent=2)+"\n")
    print("PASS all actual-path waveform groups, per-path equality controls, paired conditional and stationary summaries.",flush=True)
if __name__=="__main__":main()
