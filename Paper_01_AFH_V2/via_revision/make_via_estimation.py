#!/usr/bin/env python3
"""Construct Section VI-A vector figure from archived locked-pair audit and
model-conditional simultaneous Hoeffding bands. No simulations/selection.
Run from this folder or anywhere, from the existing shared scratch root.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.lines import Line2D

here=Path(__file__).resolve().parent
base=here.parent
pairs=pd.read_csv(base/'clarity_review_results/rescored_primary.csv')
bounds=pd.read_csv(base/'clarity_review_markov_kernel/uncertainty_horizons_output.csv')
bounds=bounds.loc[(bounds['map']=='full37_near_boundary_posthoc') & (bounds['start']==15567)].sort_values('N')
assert len(pairs)==147 and not pairs.duplicated(['c0','map_id']).any()
assert len(bounds)==3 and list(bounds.N)==[512,2048,8192] and (bounds.horizon==50).all()
assert np.isclose(3*bounds.alpha_method_per_N.iloc[0],.05)
assert (bounds.Hoeffding_lower_ppm<=100).all() and (bounds.Hoeffding_upper_ppm>=100).all()
assert np.allclose(bounds.exact_ppm,bounds.exact_ppm.iloc[0])
ppm=1e6
ref=pairs.held_risk.to_numpy()*ppm
preds=[pairs.exact_independent_risk.to_numpy()*ppm,pairs.exact_markov_risk.to_numpy()*ppm]
assert np.all(np.array(preds)>0) and np.all(ref>0)
mae=[np.mean(np.abs(p-ref)) for p in preds]
matplotlib.rcParams.update({
 "font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"],
 "font.size":8, "axes.labelsize":8, "axes.titlesize":8.5,"xtick.labelsize":7.5,
 "ytick.labelsize":7.5,"axes.unicode_minus":False,"pdf.fonttype":42,
 "ps.fonttype":42,"mathtext.fontset":"dejavusans", "axes.linewidth":.65,
 "xtick.major.width":.55,"ytick.major.width":.55,
 "xtick.major.size":2.5,"ytick.major.size":2.5,
 "xtick.minor.width":.35,"ytick.minor.width":.35,
 "xtick.minor.size":1.8,"ytick.minor.size":1.8,
 "text.color":"#20262b","axes.labelcolor":"#20262b","axes.edgecolor":"#50565b",
 "xtick.color":"#40474b","ytick.color":"#40474b","savefig.facecolor":"white",
})
fig=plt.figure(figsize=(7.1,2.62),facecolor="white")
# Two identically scaled square log plots and a wider independently scaled uncertainty panel.
a=fig.add_axes([.105,.213,.263,.713])
b=fig.add_axes([.395,.213,.263,.713])
c=fig.add_axes([.751,.213,.229,.713])
ticks=[.01,.1,1,10,100]
ticklabels=["0.01","0.1","1","10","100"]
limits=(.0045,500)
colors=["#b15c24","#246c89"]
for i,(ax,p,col,title) in enumerate(zip([a,b],preds,colors,["(a) Independent errors","(b) Markov errors"])):
 ax.set(xscale="log",yscale="log",xlim=limits,ylim=limits)
 ax.set_aspect("equal",adjustable="box")
 ax.xaxis.set_major_locator(FixedLocator(ticks));ax.yaxis.set_major_locator(FixedLocator(ticks))
 ax.xaxis.set_major_formatter(FixedFormatter(ticklabels));ax.yaxis.set_major_formatter(FixedFormatter(ticklabels))
 ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
 ax.grid(which="major",lw=.35,color="#c6cfd3",alpha=.72,zorder=0)
 ax.plot(limits,limits,color="#42494d",lw=.9,linestyle=(0,(4,3)),zorder=1)
 ax.scatter(ref,p,s=12.5,marker="o",facecolor=col,edgecolor="white",linewidth=.28,alpha=.84,zorder=2)
 ax.set_title(title,loc="left",pad=5.5,fontweight="bold")
 ax.text(.04,.94,fr"MAE = {mae[i]:.2f} ppm",ha="left",va="top",transform=ax.transAxes,
      fontsize=8.0,fontweight="bold",bbox={"facecolor":"white","alpha":.92,"edgecolor":"none","pad":1.6},zorder=4)
 if i==1: ax.tick_params(labelleft=False)
 ax.spines[['right','top']].set_visible(False)
a.set_ylabel("Analytical risk (ppm)",labelpad=4.5)
fig.text(.382,.067,"Held-replay risk (ppm)",ha="center",va="center",fontsize=8.5)
# Self-contained dashed-line key, centered under both scatter axes.
fig.add_artist(Line2D([.218,.258],[.119,.119],transform=fig.transFigure,linewidth=.9,linestyle=(0,(4,3)),color="#42494d"))
fig.text(.269,.117,"Exact agreement",ha="left",va="center",fontsize=7.4)
# Post hoc threshold example, same deterministic model; do not confuse this with a confidence interval on over-air loss.
N=np.arange(3)
plug=bounds.plugin_ppm.to_numpy();lo=bounds.Hoeffding_lower_ppm.to_numpy();hi=bounds.Hoeffding_upper_ppm.to_numpy()
c.set_xlim(-.50,2.50); c.set_ylim(78,194)
c.set_yticks([80,100,120,140,160,180]); c.set_xticks(N,["512","2,048","8,192"])
c.grid(axis="y",color="#c6cfd3",alpha=.72,linewidth=.35)
c.axhline(100,linestyle=(0,(4,3)),color="#883e32",linewidth=1.1,zorder=1)
c.errorbar(N,plug,yerr=[plug-lo,hi-plug],fmt="o",mfc="#246c89",mec="white",mew=.45,
           color="#246c89",markersize=4.4,elinewidth=1.5,capsize=3,capthick=1.1,zorder=4)
c.set_xlabel("Bridge paths per endpoint pair",fontsize=7.5,labelpad=6)
c.set_ylabel("Markov risk (ppm)",labelpad=5)
c.set_title("(c) Near-threshold risk",loc="left",pad=5.5,fontweight="bold",fontsize=8.3)
c.spines[['top','right']].set_visible(False)
c.text(.97,.97,"Exact: 99.945 ppm",ha="right",va="top",transform=c.transAxes,fontsize=7.2)
# The caption explains the 95% simultaneous intervals and the dashed 100 ppm target.
for val,tick in zip(c.get_yticks(),c.get_yticklabels()):
 if val == 100: tick.set_color("#883e32")
# exact target is deliberately NOT plotted as overlapping second horizontal line.
fig.savefig(here/"Fig_VIA_Estimation.pdf")
fig.savefig(here/"Fig_VIA_Estimation.png",dpi=400)
print(f"MAE {mae}, {len(pairs)} fixed pairs; near-target exact {bounds.exact_ppm.iloc[0]:.6f} ppm.")
