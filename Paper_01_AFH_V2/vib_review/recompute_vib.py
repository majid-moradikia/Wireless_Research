from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,ttest_rel
here=Path(__file__).resolve().parent
s=pd.read_csv(here/"21A_sessions.csv")
e=pd.read_csv(here/"21A_epoch_summary.csv")
b=pd.read_csv(here/"20B_coverage.csv")
assert s.shape[0]==576
assert not s.duplicated(["profile","policy","j"]).any()
assert (s.n_frames==6000).all()
assert (s.groupby(["profile","policy"]).size()==32).all()
print("Directional effects in H50 B0 original bridge model:")
df=b[(b.H==50)&(b.scope=="natural")&(b.policy=="B0")]
for _,r in df.iterrows():
 print(r.scenario, "miss",r.mean_ref_risk*1e6,"unconfirmed",r.mean_ref_unconfirmed*1e6,
    "delivered-unconfirmed",(r.mean_ref_unconfirmed-r.mean_ref_risk)*1e6,"duplicate",r.mean_ref_dup*1e3)
print("Policy means: risk ppm | sampled count | expected DATA & duplicates per payload | enabled K | updates/minute | fallbacks")
g=s.groupby(["profile","policy"])
d=g.agg(risk=("risk","mean"),miss=("miss_count","sum"),data=("data","mean"),dup=("dup","mean"),K=("mean_K","mean"),changes=("changes","mean"),fallback=("fallback_count","sum"),n=("j","size"))
print(d.to_string(float_format=lambda x: f"{x:.9g}"))
print("Paired within-profile differences (B5-R minus comparator) with 95% t intervals 31 df:")
records=[]
for p in ["S0","S1","S2"]:
 for comparator in ["B0","B1-A","B2-A","B3-Direct","B5-T"]:
  # B5-R minus comparator
  group=s[s.profile==p]
  a=group[group.policy=="B5-R"].sort_values("j"); b=group[group.policy==comparator].sort_values("j")
  assert np.array_equal(a.j,b.j)
  for metric,scale in [("risk",1e6),("changes",1),("data",1e3),("dup",1e3)]:
   x=(a[metric].to_numpy()-b[metric].to_numpy())*scale
   m=x.mean(); half=t.ppf(.975,31)*np.std(x,ddof=1)/np.sqrt(32)
   pv=ttest_rel(a[metric],b[metric]).pvalue
   records.append((p,comparator,metric,m,m-half,m+half,pv))
result=pd.DataFrame(records,columns=["profile","comparator","metric","mean","lo","hi","p"])
print(result[((result.metric=="risk") & result.comparator.isin(["B2-A","B3-Direct","B5-T"]))|((result.metric=="changes") & result.comparator.isin(["B2-A","B3-Direct"]))].to_string(index=False,float_format=lambda x:f"{x:.6g}"))
pvals=result[(result.metric=="risk")&(result.comparator=="B2-A")].sort_values("p")
ad=np.maximum.accumulate(pvals.p.to_numpy()*np.arange(3,0,-1))
print("Holm across 3 B5-R/B2-A risk:",list(zip(pvals.profile,ad)))
print("Complete window regime changes and exact scenario-rescore flip counts for B5-R")
z=e[(e.policy=="B5-R") & (e.subset=="all")]
print(z[["profile","n_epochs","n_stale_flip","mean_stale_frames","unique_channels_mean"]].to_string(index=False))
print(s[(s.policy=="B5-R")].groupby("profile")[["transition_epochs","fallback_count"]].sum())
print("Miss run table longest by policy:")
print(pd.read_csv(here/"21A_miss_runs.csv").groupby("policy").length.max())
# B5-T trade-off vs B5-R
for p in ["S0","S1","S2"]:
 print("B5-T minus B5-R",p,"risk ppm", (d.loc[(p,"B5-T"),"risk"]-d.loc[(p,"B5-R"),"risk"])*1e6,
   "DATA per thousand", (d.loc[(p,"B5-T"),"data"]-d.loc[(p,"B5-R"),"data"])*1e3)
result.to_csv(here/"paired_recomputed.csv",index=False)

r=pd.read_csv(here/"21A_recovery.csv")
qualifying=r[(r.policy.isin(["B3-Direct","B5-R"])) & r.restored & r.delay_ms.notna()]
print("Completed restoration count and median delay from first qualifying check, ms:")
print(qualifying.groupby("policy").delay_ms.agg(["size","median"]))
print("Right-censored B5-R exclusion periods:",sum((r.policy=="B5-R") & r.censored))
