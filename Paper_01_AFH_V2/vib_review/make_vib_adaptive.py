#!/usr/bin/env python3
"""Render the nominal 21A dynamic experiment. The figure uses original
bridge-based controller sessions, no deterministic policy reselection.
Mean rates and paired intervals are independently recomputed and checked
against the prior numeric audit before plotting.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator

here=Path(__file__).resolve().parent
s=pd.read_csv(here/"21A_sessions.csv")
audit=pd.read_csv(here/"paired_recomputed.csv")
profiles=["S0","S1","S2"]
risk_policies=["B0","B1-A","B2-A","B5-R"]
change_policies=["B2-A","B3-Direct","B5-R"]
assert len(s)==576 and not s.duplicated(["profile","policy","j"]).any()
assert (s.groupby(["profile","policy"]).size()==32).all()
assert (s.n_frames==6000).all()
means=s.groupby(["profile","policy"]).mean(numeric_only=True)
risk=np.array([[means.loc[(p,q),"risk"]*1e6 for q in risk_policies] for p in profiles])
# Session length is exactly 60 seconds, so count/session is changes/min.
chg=np.array([[means.loc[(p,q),"changes"] for q in change_policies] for p in profiles])
expected_risk=np.array([[72.87,28.48,18.48,9.06],[51.95,17.90,12.90,6.28],[43.90,12.26,8.03,5.30]])
expected_changes=np.array([[20.38,30.31,28.44],[15.25,21.13,20.16],[14.16,19.50,18.75]])
# Allow half of rounding unit, rounded half-to-even ambiguity.
assert np.max(abs(risk-expected_risk))<.00501
assert np.max(abs(chg-expected_changes))<.00501
m,lo,hi,pvals=[],[],[],[]
for i,p in enumerate(profiles):
 a=s.loc[(s.profile==p)&(s.policy=="B5-R")].sort_values("j")
 b=s.loc[(s.profile==p)&(s.policy=="B2-A")].sort_values("j")
 assert np.array_equal(a.j,b.j)
 delta=1e6*(a.risk.to_numpy()-b.risk.to_numpy())
 mu=delta.mean(); margin=t.ppf(.975,31)*delta.std(ddof=1)/np.sqrt(32)
 m.append(mu); lo.append(mu-margin); hi.append(mu+margin)
 pvals.append(ttest_rel(a.risk,b.risk).pvalue)
 row=audit.loc[(audit.profile==p)&(audit.comparator=="B2-A")&(audit.metric=="risk")].iloc[0]
 assert np.allclose([mu,mu-margin,mu+margin,pvals[-1]],[row["mean"],row["lo"],row["hi"],row["p"]],rtol=2e-13,atol=2e-13)
m=np.array(m);lo=np.array(lo);hi=np.array(hi)
# Holm correction across three pre-specified profile contrasts.
order=np.argsort(pvals)
pa=np.empty(3);pa[order]=np.minimum(1,np.maximum.accumulate(np.array(pvals)[order]*np.arange(3,0,-1)))
assert np.array_equal(pa<.05,[True,False,False])
report=pd.DataFrame({"profile":profiles,"risk_difference_ppm":m,"CI_lo_ppm":lo,"CI_hi_ppm":hi,"p":pvals,"p_Holm":pa})
report.to_csv(here/"adaptive_figure_paired.csv",index=False)
table=pd.DataFrame([{"profile":p,"policy":q,"expected_risk_ppm":means.loc[(p,q),"risk"]*1e6,
        "sampled_misses":s.loc[(s.profile==p)&(s.policy==q),"miss_count"].sum(),
        "update_rate_per_min":means.loc[(p,q),"changes"]}
        for p in profiles for q in sorted(set(risk_policies+change_policies))])
table.to_csv(here/"adaptive_figure_means.csv",index=False)
print(table.to_string(index=False))
print(report.to_string(index=False))
matplotlib.rcParams.update({
 "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":8,
 "axes.labelsize":8,"axes.titlesize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":8.0,
 "axes.unicode_minus":False,"pdf.fonttype":42,"ps.fonttype":42,
 "axes.linewidth":.65,"xtick.major.width":.55,"xtick.major.size":2.8,
 "ytick.major.width":.55,"ytick.major.size":2.8,
 "text.color":"#20262b","axes.labelcolor":"#20262b","axes.edgecolor":"#50565b",
 "xtick.color":"#40474b","ytick.color":"#40474b","savefig.facecolor":"white"})
colors={"B0":"#808990","B1-A":"#819869","B2-A":"#b15c24","B3-Direct":"#e8f3f7","B5-R":"#246c89"}
blue=colors["B5-R"]
fig=plt.figure(figsize=(7.1,2.62),facecolor="white")
a=fig.add_axes([.075,.242,.264,.674])
b=fig.add_axes([.392,.242,.239,.674])
c=fig.add_axes([.685,.242,.284,.674])
Y=np.array([0,1.2,2.4])
for ax in [a,b,c]:
 ax.set_ylim(2.99,-.59)
 ax.set_yticks(Y)
 ax.tick_params(axis="y",length=0)
 ax.grid(axis="x",lw=.4,color="#c6cfd3",alpha=.72,zorder=0)
 ax.spines[["top","right","left"]].set_visible(False)
 for h in [.6,1.8]:
  ax.axhline(h,linewidth=.35,color="#d4dadd",zorder=0)
a.set_yticklabels(profiles,fontweight="bold")
a.set_xlim(0,86);a.set_xticks([0,20,40,60,80])
a.set_title("(a) Expected deadline misses",loc="left",fontweight="bold",pad=7)
a.set_xlabel("Misses per million payloads",labelpad=4)
for j,q in enumerate(risk_policies):
 y=Y+[-.33,-.11,.11,.33][j]
 a.barh(y,risk[:,j],height=.17,color=colors[q],edgecolor=colors[q],linewidth=.45,zorder=3)
 for yz,x in zip(y,risk[:,j]):
  a.text(x+1.1,yz,f"{x:.1f}",ha="left",va="center",fontsize=6.9,clip_on=False)
b.tick_params(labelleft=False)
b.set_xlim(-18,4.8);b.set_xticks([-15,-10,-5,0])
b.set_title("(b) Paired risk difference",loc="left",fontweight="bold",pad=7)
b.set_xlabel("B5-R − B2-A (ppm)",labelpad=4)
b.axvline(0,color="#50565b",lw=1,linestyle=(0,(4,3)),zorder=1)
for i,yz in enumerate(Y):
 b.errorbar(m[i],yz,xerr=[[m[i]-lo[i]],[hi[i]-m[i]]],
     fmt="o",mfc=blue if pa[i]<.05 else "white",mec=blue,markersize=4.2,
     mew=1.25,ecolor=blue,elinewidth=1.25,capsize=2.5,capthick=1.05,zorder=4)
 b.text(m[i],yz+.27,f"{m[i]:+.2f}",ha="center",va="top",fontsize=7.1,color=blue)
c.tick_params(labelleft=False)
c.set_xlim(0,36);c.set_xticks([0,10,20,30])
c.set_title("(c) Map-change rate",loc="left",fontweight="bold",pad=7)
c.set_xlabel("Changes per minute",labelpad=4)
for j,q in enumerate(change_policies):
 y=Y+[-.25,0,.25][j]
 if q=="B3-Direct":
  c.barh(y,chg[:,j],height=.20,facecolor=colors[q],edgecolor=blue,hatch="////",linewidth=.7,zorder=3)
 else:
  c.barh(y,chg[:,j],height=.20,color=colors[q],edgecolor=colors[q],linewidth=.45,zorder=3)
 for yz,x in zip(y,chg[:,j]):
  c.text(x+.55,yz,f"{x:.1f}",ha="left",va="center",fontsize=6.9)
handles=[]
for q in ["B0","B1-A","B2-A","B3-Direct","B5-R"]:
 handles.append(Patch(facecolor=colors[q],edgecolor=blue if q=="B3-Direct" else colors[q],hatch="////" if q=="B3-Direct" else None,label=q,linewidth=.65))
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.004),ncol=5,frameon=False,
          fontsize=7.6,handlelength=1.45,handleheight=.85,columnspacing=2.0,handletextpad=.5)
fig.savefig(here/"Fig_VIB_Adaptive.pdf")
fig.savefig(here/"Fig_VIB_Adaptive.png",dpi=400)
print("PASS: session means and within-history paired CIs reconstructed; Holm result verified.")
