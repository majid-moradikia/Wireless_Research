#!/usr/bin/env python3
"""Rebuild a compact figure from the exact deterministic, locked-map rescore
and pinned original held-replay and CSA#2 trace data. No simulation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

here=Path(__file__).resolve().parent
evidence=here.parent/'analytic_kernel_inputs/vi_a_original_evidence'
pairs=pd.read_csv(here.parent/'clarity_review_results/rescored_primary.csv')
held=pd.read_csv(evidence/'example_held.csv').set_index('map_id')
trace=pd.read_csv(evidence/'example_window.csv')
maps=['m1fffffffff','m1ffffffffd']
locked=pairs[(pairs.c0==57344)&pairs.map_id.isin(maps)].set_index('map_id').loc[maps]
selected_trace=trace[(trace.counter==57372)&trace.bank_row.isin([0,36])].set_index('bank_row').loc[[0,36]]
hops=selected_trace[['s0','s1','s2','s3']].to_numpy()
assert hops.tolist()==[[6,29,5,29],[6,28,5,28]]
assert len(locked)==2 and (locked.n_episodes==128).all()
assert np.allclose(locked.held_risk.to_numpy(),held.loc[maps].held_risk.to_numpy(),rtol=1e-12,atol=0)
iid=locked.exact_independent_risk.to_numpy()*1e6
markov=locked.exact_markov_risk.to_numpy()*1e6
replay=held.loc[maps].held_risk.to_numpy()*1e6
lo=held.loc[maps].held_risk_low.to_numpy()*1e6
hi=held.loc[maps].held_risk_high.to_numpy()*1e6

matplotlib.rcParams.update({
 "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":8,
 "axes.labelsize":8,"axes.titlesize":8.5,"xtick.labelsize":8,"ytick.labelsize":7.5,
 "pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":.65,"xtick.major.size":2.5,
 "ytick.major.size":2.5,"xtick.major.width":.55,"ytick.major.width":.55,
 "text.color":"#20262b","axes.labelcolor":"#20262b","axes.edgecolor":"#50565b",
 "xtick.color":"#40474b","ytick.color":"#40474b","savefig.facecolor":"white"
})
orange="#b15c24"; blue="#246c89"; dark="#28343b"; lightgray="#eff1f2"; target="#883e32"
fig=plt.figure(figsize=(3.45,2.78),facecolor="white")
# Fixed physical size, generous type at final single-column reproduction size.
top=fig.add_axes([.055,.742,.925,.174])
top.set_xlim(0,1); top.set_ylim(0,1); top.axis("off")
fig.text(.055,.971,"(a) Hops at event 57,372",fontweight="bold",fontsize=8.6,va="top")
xcenters=[.397,.559,.721,.883]; w=.116; h=.32
for s,x in enumerate(xcenters):
    top.text(x,.99,f"S{s+1}",ha="center",va="top",fontsize=7.8,color="#46525a")
for row,(lab,y) in enumerate(zip(["Full map","Omit ch. 1"],[.60,.21])):
    top.text(.012,y,lab,ha="left",va="center",fontweight="medium",fontsize=8)
    for col,(x,val) in enumerate(zip(xcenters,hops[row])):
        changed=hops[0,col]!=hops[1,col]
        ink=(orange if row==0 else blue) if changed else "#4c565a"
        face=("#fae8d9" if row==0 else "#dcebf1") if changed else lightgray
        patch=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.004,rounding_size=.023",
                             edgecolor=ink,facecolor=face,linewidth=.85 if changed else .50)
        top.add_patch(patch)
        top.text(x,y,str(val),ha="center",va="center",color=ink,fontweight="bold" if changed else "normal",fontsize=8.7)
fig.text(.055,.691,"(b) Mean risk over 50 events from 57,344",fontweight="bold",fontsize=8.6,va="top")
ax=fig.add_axes([.172,.217,.79,.421])
ax.set(yscale="log",ylim=(.007,400),xlim=(-.48,1.48))
ticks=[.01,.1,1,10,100]
ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter(["0.01","0.1","1","10","100"]))
ax.yaxis.set_minor_formatter(NullFormatter()); ax.tick_params(axis="y",which="minor",length=0)
ax.grid(axis="y",which="major",color="#d2d9dc",lw=.42,zorder=0)
ax.axhline(100,color=target,linestyle=(0,(4,3)),lw=.95,zorder=1)
ax.text(1.45,100*1.08,"100 ppm target",va="bottom",ha="right",fontsize=7.5,color=target)
x=np.array([0.,1.]); dx=.18
ax.plot(x-dx,iid,linestyle="none",marker="s",markersize=4.7,mfc=orange,mec="white",mew=.4,zorder=3)
ax.plot(x,markov,linestyle="none",marker="o",markersize=5.0,mfc=blue,mec="white",mew=.4,zorder=3)
ax.errorbar(x+dx,replay,yerr=[replay-lo,hi-replay],fmt="D",markersize=4.65,mfc=dark,mec="white",mew=.4,
            color=dark,elinewidth=1.10,capsize=2.6,capthick=.9,zorder=4)
# Group size labels make it clear these are horizon risks for maps.
ax.set_xticks(x,["Full map (37)","Omit ch. 1 (36)"])
ax.tick_params(axis="x",length=0,pad=3)
ax.set_ylabel("Miss risk (ppm)",labelpad=4.8)
ax.spines[['top','right']].set_visible(False)
handles=[
 Line2D([0],[0],marker="s",color="none",markerfacecolor=orange,markeredgecolor="white",markersize=5.5,label="IID"),
 Line2D([0],[0],marker="o",color="none",markerfacecolor=blue,markeredgecolor="white",markersize=5.5,label="Markov"),
 Line2D([0],[0],marker="D",color=dark,markerfacecolor=dark,markeredgecolor="white",markersize=5.0,label="Held (95% CI)",lw=1.0)]
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.021),frameon=False,ncol=3,fontsize=7.9,
           handletextpad=.32,columnspacing=1.12,handlelength=1.2,borderaxespad=0)
fig.savefig(here/"Fig_VIA_Remap.pdf")
fig.savefig(here/"Fig_VIA_Remap.png",dpi=400)
print("Exact IID / Markov / held ppm / lower / upper:")
for i,m in enumerate(maps): print(m,iid[i],markov[i],replay[i],lo[i],hi[i])
