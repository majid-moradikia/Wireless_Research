#!/usr/bin/env python3
"""Original bridge-calibration reproduction and finite-sample DATA-risk audit.

Pinned source: Paper_01_AFH/src/afh/interference.py and phy.py at commit
03428ec9750bfe805c88d6cbbe6786ff06918fc7. No controller or remote edits.
Uses exact independently validated nominal 2ms DATA F as comparison only.
"""
from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations
import hashlib
import json
from math import ceil, expm1
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent
sys.path.insert(0, str(INPUT / "correlation_investigation"))
from investigate_correlation import (PI, ONE, AA, START, HORIZON, csa2_channels,
                                    horizon, matrices, score, describe)

N_VALUES = (512, 2048, 8192)
SEED = 2001
ALPHA = .05
PPM = 1e6
MAPS = {
    "all37": tuple(range(37)),
    "B1_K36_published": tuple(k for k in range(37) if 0x1FFFFFFFFD & (1 << k)),
    "B2_B3_K36_published": tuple(k for k in range(37) if 0x1FFFFFFFFB & (1 << k)),
    "B4_K36_published": tuple(k for k in range(37) if 0x0FFFFFFFFF & (1 << k)),
}


def read_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def transition(pi, tau, dt):
    change = -expm1(-dt/tau)
    up, down = pi*change, (1-pi)*change
    return np.array([[1-up, up], [down, 1-down]])


def _path(rng, pi, tau, duration, state):
    """Exact pinned conditional-start exponential holding path (microseconds)."""
    if pi in (0,1):
        return ([(0.0,duration)] if pi else []), int(pi)
    means = (tau/pi, tau/(1-pi))
    t, busy = 0.0, []
    for _ in range(10_000_000):
        jump = t + rng.exponential(means[state])
        if state and jump > t:
            busy.append((t,min(jump,duration)))
        if jump >= duration:
            return busy, (1-state if jump==duration else state)
        t,state=jump,1-state
    raise RuntimeError("CTMC exceeded jump limit")


def bridges(cfg, n, seed=SEED):
    """Pinned rejection generator's valid-input core; original group RNG order.

    A fresh generator starts at the same seed for each n; subsequent endpoint
    groups consume different RNG offsets at different n. Thus these whole
    bridge banks need not be nested and are not independent across n.
    """
    rng = np.random.default_rng(seed)
    process,cal,ble=cfg["traffic"]["external"],cfg["kernel_calibration"],cfg["ble"]
    pi,tau=process["busy_fraction"],process["correlation_time_us"]
    duration=cal["duration_per_interval_us"]
    windows=[(0,ble["data_duration_us"]),(ble["ack_offset_us"],ble["ack_duration_us"])]
    trans=transition(pi,tau,duration)
    samples,logs={},[]
    for start in (0,1):
        for end in (0,1):
            p=trans[start,end]
            assert p>0
            accepted=[]
            limit=min(1_000_000,ceil(4*n/p))
            for draws in range(1,limit+1):
                busy,terminal=_path(rng,pi,tau,duration,start)
                if terminal!=end:
                    continue
                accepted.append([sum(max(0.0,min(b,t+width)-max(a,t)) for a,b in busy)/width
                                 for t,width in windows])
                if len(accepted)==n:
                    break
            if len(accepted)!=n:
                raise RuntimeError(f"Bridge {start}->{end} did not reach {n} accepted samples")
            vals=np.clip(np.asarray(accepted),0.,1.)
            samples[start,end]=vals
            logs.append(dict(n=n, seed=seed, start_state=start, end_state=end,
                             P=trans[start,end], accepted=n, attempted=draws,
                             mean_data_occupation=vals[:,0].mean(),
                             se_data_occupation=vals[:,0].std(ddof=1)/np.sqrt(n),
                             samples_sha256=hashlib.sha256(vals.tobytes()).hexdigest()))
    return samples,trans,logs


def load_per():
    """Reproduce pinned DATA PER from archived dBm link powers and 560-bit LUT."""
    rows=sorted([r for r in read_csv(INPUT/"20_channel_link_external_only.csv")
                 if r["activity_state"]=="ext_off_local_off"],key=lambda r:int(r["channel"]))
    assert [int(r["channel"]) for r in rows]==list(range(37))
    lut=sorted([r for r in read_csv(INPUT/"paper01_gfsk_per.csv")
                if int(r["bit_block_length"])==560],key=lambda r:float(r["sinr_db"]))
    db=np.array([float(r["sinr_db"]) for r in lut])
    probs=np.array([float(r["per_jeffreys"]) for r in lut])
    assert np.max(np.diff(probs)) <= 0. # nonincreasing with SINR
    logodds=logit(np.clip(probs,1e-12,1-1e-12))
    S,N,J=[1e-3*10**(np.array([float(r[col]) for r in rows])/10)
           for col in ("desired_data_dbm","noise_earbud_dbm","external_earbud_on_dbm")]
    def eval(u):
        u=np.atleast_1d(u)
        return expit(np.interp(10*np.log10(S[:,None]/(N[:,None]+J[:,None]*u[None,:])),
                               db,logodds))
    return eval


def dkw_mean_bounds(values, eps, support_lo, support_hi):
    """Integrate clipped empirical CDF bands (equivalent to tail-mass trimming).

    For monotone per-channel PER, the same occupation CDF band implies these
    bounds simultaneously over all channels within each endpoint group.
    Remove at most eps probability from empirical upper tail to support_lo
    for lower mean; remove from lower tail to support_hi for upper mean.
    """
    z=np.sort(values,axis=1)
    n=z.shape[1]
    m=eps*n
    j=int(np.floor(m)); frac=m-j
    removed_low=(z[:,:j].sum(axis=1)+frac*z[:,j])/n
    removed_high=(z[:,n-j:].sum(axis=1)+frac*z[:,n-j-1])/n
    mean=z.mean(axis=1)
    return mean-removed_high+eps*support_lo,mean-removed_low+eps*support_hi


def kernel_and_ci(samples, trans, evaluate, n, alpha_n):
    """Familywise-valid intersection of support-scaled EB and trimmed DKW.

    All three n values share total family alpha=.05/3 each, then each n
    splits alpha_n equally between the two methods. EB union over all
    nonconstant channels and endpoint groups; DKW union over 4 groups only.
    No independence across channels or across n is needed.
    """
    endpoints=evaluate([0.,1.])
    lo,hi=endpoints.T
    ranges=hi-lo
    assert np.min(ranges)>=0
    m=4*int(np.count_nonzero(ranges>0))
    L=np.log(4*m/(alpha_n/2)) # MP Theorem 4, two-sided union
    eps=np.sqrt(np.log(8/(alpha_n/2))/(2*n)) # DKW 4-group union
    means,var,eblo,ebhi,dklo,dkhi=[np.empty((37,2,2)) for _ in range(6)]
    for (x,y),val in samples.items():
        qs=evaluate(val[:,0])
        mean=qs.mean(axis=1)
        variance=qs.var(axis=1,ddof=1)
        # Known support of each monotone PER response, NOT empirical range.
        radius=np.sqrt(2*variance*L/n)+7*ranges*L/(3*(n-1))
        a,b=dkw_mean_bounds(qs,eps,lo,hi)
        means[:,x,y],var[:,x,y]=mean,variance
        eblo[:,x,y],ebhi[:,x,y]=np.maximum(lo,mean-radius),np.minimum(hi,mean+radius)
        dklo[:,x,y],dkhi[:,x,y]=np.maximum(lo,a),np.minimum(hi,b)
        # Channels on a PER plateau are exactly deterministic regardless of
        # path; avoid a variance estimate roundoff perturbing that fact.
        const=ranges==0
        for arr in (means,eblo,ebhi,dklo,dkhi):
            arr[const,x,y]=lo[const]
        var[const,x,y]=0.
    low=np.maximum(eblo,dklo)
    high=np.minimum(ebhi,dkhi)
    assert np.max(low-high)<1e-15
    return dict(Fhat=means*trans, mean=means, variance=var,
                EB_lo=eblo*trans, EB_hi=ebhi*trans, DKW_lo=dklo*trans, DKW_hi=dkhi*trans,
                lo=low*trans,hi=high*trans,range=ranges,eb_log=L,dkw_eps=eps,
                cells_nonconstant=m)


def oracle_telescope(true,hat,hops):
    """Deterministic check, replacing one factor at a time.

    |Rhat-R| <= sum_i pi Fhat_prefix |Fhat-F|_i Ftrue_suffix 1.
    True F is needed, so this is *not* an operational CI.
    """
    h=len(hops)
    m=hops.shape[1]
    prefix=np.broadcast_to(PI,(h,2)).copy()
    suffix=[None]*(m+1)
    suffix[m]=np.broadcast_to(ONE,(h,2)).copy()
    for i in reversed(range(m)):
        suffix[i]=np.einsum("...ij,...j->...i",true[hops[:,i]],suffix[i+1])
    signed=np.zeros(h); absolute=np.zeros(h)
    for i in range(m):
        diff=(hat-true)[hops[:,i]]
        signed+=np.einsum("...i,...ij,...j->...",prefix,diff,suffix[i+1])
        absolute+=np.einsum("...i,...ij,...j->...",prefix,abs(diff),suffix[i+1])
        prefix=np.einsum("...i,...ij->...j",prefix,hat[hops[:,i]])
    return signed,absolute


def main():
    cfg=json.loads((INPUT/"pilot.json").read_text())
    nominal=matrices()[2.]
    archived=np.array([float(r["per_data"]) for r in sorted(
        [r for r in read_csv(INPUT/"20_marginal.csv") if r["scenario"]=="external_only"],
        key=lambda r:int(r["channel"]))])
    per=load_per()
    records,cells,maps,events,logs,pairwise,text=[],[],[],[],[],[],[]
    hs={name:Counter(map(tuple,horizon(used))) for name,used in MAPS.items()}
    def report(s=""):
        print(s); text.append(s)
    report("Finite bridge calibration investigation: nominal external DATA only")
    report(f"Seed={SEED}; N per endpoint group={N_VALUES}; family confidence level={1-ALPHA:.0%}.")
    report("Actual exact-kernel errors versus original bridge estimates; risk units are expected misses per million payloads.")
    report("Simultaneous 95% confidence across all 3 N values, all 37 channels, and 4 endpoints; no channel-independence assumption.")
    report("Intervals intersect support-scaled empirical Bernstein with trimmed occupation DKW (half alpha budget each).")
    for n in N_VALUES:
        sam,trans,log=bridges(cfg,n)
        logs.extend(log)
        ci=kernel_and_ci(sam,trans,per,n,ALPHA/len(N_VALUES))
        hat,lo,hi=ci["Fhat"],ci["lo"],ci["hi"]
        empirical_q=PI@hat@ONE
        exact_q=PI@nominal@ONE
        if n==512:
            archive_err=np.max(abs(empirical_q-archived))
            report(f"512-bridge archived stationary marginal max deviation={archive_err:.4g}")
            assert archive_err < 1e-12
        diff=hat-nominal
        gap=np.maximum(lo-nominal,nominal-hi)
        assert gap.max()<=1e-13
        records.append(dict(n=n,seed=SEED,cell_count=nominal.size,nonconstant_cells=ci["cells_nonconstant"],
                            max_abs_F_error=np.max(abs(diff)),mean_abs_F_error=np.mean(abs(diff)),
                            max_abs_marginal_error=np.max(abs(empirical_q-exact_q)),
                            mean_abs_marginal_error=np.mean(abs(empirical_q-exact_q)),
                            max_F_CI_width=np.max(hi-lo),mean_F_CI_width=np.mean(hi-lo),
                            max_F_EB_width=np.max(ci["EB_hi"]-ci["EB_lo"]),
                            max_F_DKW_width=np.max(ci["DKW_hi"]-ci["DKW_lo"]),
                            dkw_eps=ci["dkw_eps"],eb_log=ci["eb_log"],
                            covered_cells=np.sum((nominal>=lo-1e-13)&(nominal<=hi+1e-13))))
        report(f"N={n}: max |Fhat-F|={np.max(abs(diff)):.8g}; max marginal error="
               f"{np.max(abs(empirical_q-exact_q)):.8g}; all 148 F cells covered; max F CI width {np.max(hi-lo):.7g}.")
        for k in range(37):
            for x,y in ((0,0),(0,1),(1,0),(1,1)):
                cells.append(dict(n=n,channel=k,start_state=x,end_state=y,P=trans[x,y],per_range=ci["range"][k],
                                  conditional_mean=ci["mean"][k,x,y],conditional_variance=ci["variance"][k,x,y],
                                  F_true=nominal[k,x,y],Fhat=hat[k,x,y],signed_error=diff[k,x,y],
                                  EB_lo=ci["EB_lo"][k,x,y],EB_hi=ci["EB_hi"][k,x,y],
                                  DKW_lo=ci["DKW_lo"][k,x,y],DKW_hi=ci["DKW_hi"][k,x,y],
                                  joint_lo=lo[k,x,y],joint_hi=hi[k,x,y],
                                  covered=bool(nominal[k,x,y]>=lo[k,x,y]-1e-13 and nominal[k,x,y]<=hi[k,x,y]+1e-13)))
        for name,used in MAPS.items():
            hops=horizon(used)
            r_true,r_hat=score(nominal,hops),score(hat,hops)
            r_lo,r_hi=score(lo,hops),score(hi,hops)
            eblo,ebhi=score(ci["EB_lo"],hops),score(ci["EB_hi"],hops)
            dklo,dkhi=score(ci["DKW_lo"],hops),score(ci["DKW_hi"],hops)
            signed,oracle=oracle_telescope(nominal,hat,hops)
            assert np.max(abs(signed-(r_hat-r_true)))<1e-13
            assert np.all(abs(r_hat-r_true)<=oracle+1e-13)
            assert np.all(r_true>=r_lo-1e-13) and np.all(r_true<=r_hi+1e-13)
            row=dict(n=n,map=name,channels=len(used),horizon_events=len(hops),
                     true_ppm=PPM*r_true.mean(),estimate_ppm=PPM*r_hat.mean(),
                     signed_error_ppm=PPM*(r_hat-r_true).mean(),
                     relative_error=(r_hat.mean()/r_true.mean()-1),
                     mean_abs_event_error_ppm=PPM*abs(r_hat-r_true).mean(),
                     max_abs_event_error_ppm=PPM*abs(r_hat-r_true).max(),
                     EB_lower_ppm=PPM*eblo.mean(),EB_upper_ppm=PPM*ebhi.mean(),
                     DKW_lower_ppm=PPM*dklo.mean(),DKW_upper_ppm=PPM*dkhi.mean(),
                     joint_lower_ppm=PPM*r_lo.mean(),joint_upper_ppm=PPM*r_hi.mean(),
                     max_event_upper_ppm=PPM*r_hi.max(),
                     oracle_abs_telescope_bound_ppm=PPM*oracle.mean(),
                     covered_events=int(np.sum((r_true>=r_lo-1e-13)&(r_true<=r_hi+1e-13))),
                     nominal_deadline_feasible_upper=bool(r_hi.mean()<=cfg["optimizer"]["epsilon_deadline_miss"]))
            maps.append(row)
            report(f"  {name}: exact={row['true_ppm']:.9g} ppm; estimate={row['estimate_ppm']:.9g}; "
                   f"signed error={row['signed_error_ppm']:+.7g}; joint 95% CI="
                   f"[{row['joint_lower_ppm']:.7g}, {row['joint_upper_ppm']:.7g}]; "
                   f"covered={row['covered_events']}/{len(hops)}.")
            for i,seq in enumerate(hops):
                events.append(dict(n=n,map=name,event_counter=START+i,hops=describe(seq),
                                   true_ppm=PPM*r_true[i],estimate_ppm=PPM*r_hat[i],
                                   signed_error_ppm=PPM*(r_hat[i]-r_true[i]),
                                   lower_ppm=PPM*r_lo[i],upper_ppm=PPM*r_hi[i],
                                   oracle_abs_telescope_bound_ppm=PPM*oracle[i],
                                   covered=bool(r_true[i]>=r_lo[i]-1e-13 and r_true[i]<=r_hi[i]+1e-13)))
        # Differences of fixed-map horizon risks: identical ordered sequences
        # have identical risk for every kernel, so cancel their counts before
        # interval propagation. No statistical independence between maps.
        for name_a,name_b in combinations(MAPS,2):
            counts=hs[name_a].copy(); counts.subtract(hs[name_b])
            counts={seq:w for seq,w in counts.items() if w}
            seqs=np.array(list(counts))
            coeff=np.array(list(counts.values()),dtype=float)/HORIZON
            pos,neg=np.maximum(coeff,0),np.minimum(coeff,0)
            l,u=score(lo,seqs),score(hi,seqs)
            true_diff=float(coeff@score(nominal,seqs))*PPM
            hat_diff=float(coeff@score(hat,seqs))*PPM
            lower=float(pos@l+neg@u)*PPM
            upper=float(pos@u+neg@l)*PPM
            assert lower-1e-7<=true_diff<=upper+1e-7
            cancelled=HORIZON-sum(max(0,w) for w in counts.values())
            pairwise.append(dict(n=n,map_a=name_a,map_b=name_b,identical_sequence_count_cancelled=cancelled,
                                 true_A_minus_B_ppm=true_diff,hat_A_minus_B_ppm=hat_diff,
                                 joint_lower_difference_ppm=lower,joint_upper_difference_ppm=upper,
                                 certified_order="A>B" if lower>0 else "A<B" if upper<0 else "unresolved"))
            report(f"  Paired {name_a} - {name_b}: cancel {cancelled}/50 sequences; "
                   f"exact difference={true_diff:+.7g} ppm; joint CI=[{lower:+.7g}, {upper:+.7g}].")
        report()
    write_csv("kernel_summary.csv",records)
    write_csv("kernel_cells.csv",cells)
    write_csv("map_risk_summary.csv",maps)
    write_csv("event_risks.csv",events)
    write_csv("bridge_sample_logs.csv",logs)
    write_csv("paired_map_differences.csv",pairwise)
    report(f"Checked {len(cells)} kernel-cell estimates and {len(events)} event risk estimates; all observed exact values within joint intervals.")
    report("Coverage is conditional on the fixed synthetic PHY, CTMC model, exact P, and iid conditional path draws; it does NOT cover model/PHY/traffic-estimation error.")
    (HERE/"results.txt").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    main()
