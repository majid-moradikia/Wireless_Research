#!/usr/bin/env python3
"""Check pinned stage23/24-25/26 archives at the history-block level.
Optionally verify all archived session aggregates and paired differences if
the corresponding sessions.csv files are available. No simulation rerun.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.stats import t,ttest_1samp
here=Path(__file__).resolve().parent
def load(stage,f):return pd.read_csv(here/stage/f)
def near(a,b,what=""):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=1e-9,atol=3e-10,err_msg=what)
def ci(x):
    x=np.asarray(x,float);assert len(x)==32
    mu=x.mean();half=t.ppf(.975,31)*x.std(ddof=1)/np.sqrt(32)
    p=ttest_1samp(x,0).pvalue
    # scipy rare all-zero contrast: treat no evidence as p=1
    if np.all(x==0):p=1.
    return mu,mu-half,mu+half,p
def holm(p):
    p=np.array(p,float);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out
def select_factor(curve,target,update_primary=False):
    a=np.round(abs(curve.frac36.to_numpy()-target["target_fraction"]),12)
    b=np.round(abs(curve.changes.to_numpy()-target["target_changes"]),12)
    ix=np.lexsort((-curve.factor.to_numpy(),a if update_primary else b,b if update_primary else a))[0]
    return float(curve.factor.iloc[ix])

# Stage 23: original equal-threshold comparison, separate trajectories.
b23=load("stage23","23_blocks.csv");a23=load("stage23","23_summary.csv")
cells23=load("stage23","23_cells.csv")
mech23=load("stage23","23_mechanism.csv")
crows=[]
for tau in [250,2000,8000]:
    b=b23[(b23.subset=="new_both")&(b23.tau_us==tau)].sort_values("j")
    c=cells23[(cells23.uid>0)&(cells23.phase>0)&(cells23.tau_us==tau)]
    a=a23[(a23.subset=="new_both")&(a23.tau_us==tau)].iloc[0]
    assert len(b)==32 and len(c)==21 and b.j.nunique()==32
    for metric in ["risk_ppm","frames_K36","changes","data","dup","miss_count"]:
        for policy in ["b0","b2","b5"]:
            k=f"{policy}_{metric}"
            near(b[k].mean(),a[k],k)
            near(c[k].mean(),a[k],k+" cells")
    delta=b.b5_risk_ppm-b.b2_risk_ppm;near(delta,b.delta_ppm,"stage23 per-history")
    mu,lo,hi,p=ci(delta);near([mu,lo,hi],[a.delta_ppm,a.lo_ppm,a.hi_ppm])
    m=mech23[(mech23.uid>0)&(mech23.phase>0)&(mech23.tau_us==tau)]
    assert len(m)==21*32*4
    mmean=m.groupby("category").mean(numeric_only=True)
    near(mmean.contribution_ppm.sum(),mu,"mechanism reconstruction")
    near(mmean.frames.sum(),6000)
    r=dict(tau_us=tau,b2_ppm=b.b2_risk_ppm.mean(),b5_ppm=b.b5_risk_ppm.mean(),
           delta_ppm=mu,lo_ppm=lo,hi_ppm=hi,p_raw=p,
           reduction_pct=-mu/b.b2_risk_ppm.mean()*100,
           b2_frac36=b.b2_frames_K36.mean()/6000,b5_frac36=b.b5_frames_K36.mean()/6000,
           r_only_excludes_contrib_ppm=mmean.loc["b2_full_b5_reduced","contribution_ppm"],
           same_map_frac=mmean.loc["same_map","frames"]/6000)
    crows.append(r)
common=pd.DataFrame(crows);common.to_csv(here/"common_threshold_verified.csv",index=False)
print("COMMON THRESHOLD (separate original stage23 seed):");print(common.to_string(index=False))
print("2-ms share of net reduction explained by R-only exclusion (descriptive):",common.loc[common.tau_us==2000,"r_only_excludes_contrib_ppm"].iloc[0]/common.loc[common.tau_us==2000,"delta_ppm"].iloc[0])

# Calibrations: select λ over original schedule-only curve.
f24=json.load(open(here/"stage24_25/factor.json"));cal24=load("stage24_25","calibration.csv")
near(select_factor(cal24,f24),f24["factor"])
near(select_factor(cal24,f24,True),f24["changes_factor"])
f26=json.load(open(here/"stage26/frozen_factors.json"))["settings"]
cal26=load("stage26","calibration.csv")
for tau in [250,2000,8000]:
    target=f26[str(tau)]
    near(select_factor(cal26[cal26.tau_us==tau],target),target["factor"])
print("Schedule-only calibration factors",f26,"nominal matched-update factor",f24["changes_factor"])

# Stage 24/25 sensitivity: history-block means and all nine confirmatory secondary Holm tests.
b25=load("stage24_25","blocks.csv");a25=load("stage24_25","paired.csv");sum25=load("stage24_25","summary.csv")
cases=["nominal","low_p","high_p","short_tau","long_tau","fade_error","switch_current","switch_delayed","gamma","high_load"]
srows=[]
for case in cases:
    b=b25[(b25["case"]==case)&(b25.comparator=="B2-M")].sort_values("j")
    a=a25[(a25["case"]==case)&(a25.comparator=="B2-M")].iloc[0]
    x=sum25[(sum25["case"]==case)].set_index("policy")
    mu,lo,hi,p=ci(b.delta_ppm);near([mu,lo,hi,p],[a.delta_ppm,a.lo_ppm,a.hi_ppm,a.p_raw])
    near(x.loc["B5-R","risk_ppm"]-x.loc["B2-M","risk_ppm"],mu,"absolute vs paired summary")
    df,dflo,dfhi,_=ci(b.delta_frac36_pp);near([df,dflo,dfhi],[a.delta_frac36_pp,a.lo_frac36_pp,a.hi_frac36_pp])
    near((x.loc["B5-R","frac36"]-x.loc["B2-M","frac36"])*100,df)
    srows.append(dict(case=case,b2m_ppm=x.loc["B2-M","risk_ppm"],b5r_ppm=x.loc["B5-R","risk_ppm"],delta_ppm=mu,lo_ppm=lo,hi_ppm=hi,p_raw=p,delta_frac36_pp=df,lo_frac36_pp=dflo,hi_frac36_pp=dfhi,b2m_frac36=x.loc["B2-M","frac36"],b5r_frac36=x.loc["B5-R","frac36"],b2m_changes=x.loc["B2-M","changes"],b5r_changes=x.loc["B5-R","changes"]))
sensitivity=pd.DataFrame(srows);sensitivity["p_holm"]=np.nan;sensitivity.loc[1:,"p_holm"]=holm(sensitivity.loc[1:,"p_raw"])
for row in sensitivity.itertuples():
    a=a25[(a25["case"]==row.case)&(a25.comparator=="B2-M")].iloc[0]
    if row.case!="nominal":near(row.p_holm,a.p_holm)
sensitivity.to_csv(here/"sensitivity_verified.csv",index=False)
print("SENSITIVITY (no recalibration, 9 secondary Holm tests):");print(sensitivity.to_string(index=False))
b=b25[(b25["case"]=="nominal")&(b25.comparator=="B2-U")]
a=a25[(a25["case"]=="nominal")&(a25.comparator=="B2-U")].iloc[0]
x=sum25[sum25["case"]=="nominal"].set_index("policy")
m,lo,hi,p=ci(b.delta_ppm);near([m,lo,hi,p],[a.delta_ppm,a.lo_ppm,a.hi_ppm,a.p_raw])
print("Nominal update-match control (not additionally Holm-adjusted):",x.loc["B2-U",["factor","risk_ppm","changes","frac36"]].to_dict(),x.loc["B5-R",["risk_ppm","changes","frac36"]].to_dict(),m,lo,hi,p)
assert abs(x.loc["B2-U","changes"]-x.loc["B5-R","changes"])<=1

# Stage 26: held-link mean/exclusion match, 2 ms archived, two new tests only.
b26=load("stage26","blocks.csv");a26=load("stage26","paired.csv")
s26=load("stage26","summary.csv");bal=load("stage26","matched_balance.csv")
cells26=load("stage26","per_link.csv");mrows=[]
for tau in [250,2000,8000]:
    b=b26[(b26.tau_us==tau)&(b26.comparator=="B2-M")].sort_values("j")
    a=a26[(a26.tau_us==tau)&(a26.comparator=="B2-M")].iloc[0]
    c=cells26[(cells26.tau_us==tau)&(cells26.comparator=="B2-M")]
    x=s26[s26.tau_us==tau].set_index("policy");q=bal[bal.tau_us==tau].iloc[0]
    assert len(b)==32 and len(c)==21
    mu,lo,hi,p=ci(b.delta_ppm);near([mu,lo,hi,p],[a.delta_ppm,a.lo_ppm,a.hi_ppm,a.p_raw])
    near([c.b5r_ppm.mean(),c.comparator_ppm.mean(),b.b5r_ppm.mean(),b.comparator_ppm.mean()],[x.loc["B5-R","risk_ppm"],x.loc["B2-M","risk_ppm"]]*2)
    near([b.b5r_misses.sum(),b.comparator_misses.sum(),c.b5r_misses.sum(),c.comparator_misses.sum()],[x.loc["B5-R","miss_total"],x.loc["B2-M","miss_total"]]*2)
    for d,k,scale in [("delta_frac36_pp","frac36",100),("delta_changes","changes",1),("delta_data","data",1),("delta_dup","dup",1),("delta_held_exceed_pp","held_exceed_pct",1)]:
        near(b[d].mean(),(x.loc["B5-R",k]-x.loc["B2-M",k])*scale,d)
    near([q.b5r_frac36,q.b2m_frac36,q.factor],[x.loc["B5-R","frac36"],x.loc["B2-M","frac36"],x.loc["B2-M","factor"]])
    near(q.delta_frac36_pp,b.delta_frac36_pp.mean());assert abs(q.delta_frac36_pp)<=1 and bool(q.matched)
    ba=b26[(b26.tau_us==tau)&(b26.comparator=="B2-A")]
    near(ba.comparator_ppm.mean(),x.loc["B2-A","risk_ppm"])
    mrows.append(dict(tau_us=tau,source=x.source.iloc[0],factor=q.factor,b2a_ppm=x.loc["B2-A","risk_ppm"],b2m_ppm=x.loc["B2-M","risk_ppm"],b5r_ppm=x.loc["B5-R","risk_ppm"],delta_ppm=mu,lo_ppm=lo,hi_ppm=hi,p_raw=p,
        b2m_frac36=q.b2m_frac36,b5r_frac36=q.b5r_frac36,delta_frac36_pp=q.delta_frac36_pp,b2m_changes=q.b2m_changes,b5r_changes=q.b5r_changes,
        reduction_pct=-mu/x.loc["B2-M","risk_ppm"]*100,held_exceed_b2m_pct=x.loc["B2-M","held_exceed_pct"],held_exceed_b5r_pct=x.loc["B5-R","held_exceed_pct"],
        b2m_misses=x.loc["B2-M","miss_total"],b5r_misses=x.loc["B5-R","miss_total"],delta_data_per1000=b.delta_data.mean()*1000,delta_dup_per1000=b.delta_dup.mean()*1000,links_lower=(c.delta_ppm<0).sum(),links_higher=(c.delta_ppm>0).sum()))
matched=pd.DataFrame(mrows)
matched["p_holm"]=np.nan;sel=matched.tau_us.isin([250,8000]);matched.loc[sel,"p_holm"]=holm(matched.loc[sel,"p_raw"])
for row in matched.itertuples():
    a=a26[(a26.tau_us==row.tau_us)&(a26.comparator=="B2-M")].iloc[0]
    if row.tau_us!=2000:near(row.p_holm,a.p_holm)
matched.to_csv(here/"matched_persistence_verified.csv",index=False)
print("MATCHED PERSISTENCE (only .25 and 8ms new, Holm across two):");print(matched.to_string(index=False))
# Interaction, a descriptive secondary contrast, shares history j across settings.
bshort=b26[(b26.tau_us==250)&(b26.comparator=="B2-M")].sort_values("j");blong=b26[(b26.tau_us==8000)&(b26.comparator=="B2-M")].sort_values("j")
assert np.array_equal(bshort.j,blong.j);m,lo,hi,p=ci(blong.delta_ppm.to_numpy()-bshort.delta_ppm.to_numpy())
a=load("stage26","interaction.csv").query('comparator=="B2-M"').iloc[0]
near([m,lo,hi],[a.delta_ppm,a.lo_ppm,a.hi_ppm])
print("Descriptive long-minus-short paired contrast:",m,lo,hi,p)
print("PASS: pinned aggregate means, history-block contrasts, calibration factors and Holm families.")

# Optional full raw archive verification (all necessary compact source CSVs above suffice).
for stage,nn,keys,summary in [("stage24_25",20832,["case","policy"],sum25),("stage26",6048,["tau_us","policy"],s26)]:
    path=here/stage/"sessions.csv"
    if not path.exists():continue
    rr=pd.read_csv(path)
    assert len(rr)==nn
    assert (rr.n_frames==6000).all() and (rr.n_complete==119).all()
    uniq=keys+["j","uid","phase"]
    assert not rr.duplicated(uniq).any()
    g=rr.groupby(keys,sort=False)
    for kk,d in g:
        assert len(d)==21*32 and (d.groupby("j").size()==21).all()
        row=summary[np.logical_and.reduce([(summary[k]==val) for k,val in zip(keys,kk)])].iloc[0]
        for k in ["risk_ppm","frac36","changes","held_exceed_pct","data","dup"]:
            near(d[k].mean(),row[k],stage+" "+str(kk)+" "+k)
        near(d.miss_count.sum(),row.miss_total)
    # Verify per-j paired differences derived directly from sessions against archived blocks.
    blk=load(stage,"blocks.csv");cond=keys[0]
    for (k,cmp),d in blk.groupby([cond,"comparator"]):
        z=rr[rr[cond]==k]
        ap=z[z.policy=="B5-R"].set_index(["uid","phase","j"]).sort_index()
        bp=z[z.policy==cmp].set_index(["uid","phase","j"]).sort_index()
        assert ap.index.equals(bp.index)
        for col,src,scale in [("delta_ppm","risk_ppm",1),("delta_frac36_pp","frac36",100),("delta_changes","changes",1),("delta_data","data",1),("delta_dup","dup",1),("delta_held_exceed_pp","held_exceed_pct",1)]:
            raw=(ap[src]-bp[src]).groupby("j").mean().sort_index()*scale
            near(raw,d.sort_values("j")[col],stage+" raw vs blocks "+col)
    print("PASS complete archived raw session reaggregation:",stage,len(rr),"rows")
