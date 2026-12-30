"""Publication-style evaluation figure; approximate crossed two-axis t31 bands."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import t
HERE=Path(__file__).resolve().parent
REPLAY=HERE.parent/'replay'
taus=[250,2000,8000];lab=["0.25","2","8"]
pols=["B2-A","B2-M","B5-R"];colors=["#a7adb4","#6486aa","#168477"]
rows=[];matched=[]
for tau in taus:
 p=REPLAY/f'tau{tau}'
 data=pd.read_csv(p/'summary.csv').set_index('policy')
 contrast=np.load(p/'history_block_contrasts.npz')['d_ppm'][1]
 mu=contrast.mean();sh=contrast.mean(1).std(ddof=1)/np.sqrt(32);sb=contrast.mean(0).std(ddof=1)/np.sqrt(32)
 se=np.hypot(sh,sb);c=t.ppf(.975,31);h=c*se
 dd=pd.read_csv(p/'paired.csv').iloc[1]
 rows.append([data.loc[x,'risk_ppm'] for x in pols])
 matched.append(dict(tau_us=tau,delta=mu,history_lo=dd.lo_ppm,history_hi=dd.hi_ppm,lo=mu-h,hi=mu+h,
        match_pp=dd.delta_frac36_pp,chgap=dd.delta_changes,bankse=sb,historyse=sh))
df=pd.DataFrame(matched);df.to_csv(HERE/'figure_data.csv',index=False,float_format='%.16g')
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":9,"axes.titlesize":9,
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"xtick.major.width":.6,
 "ytick.major.width":.6,"pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":300})
fig,ax=plt.subplots(1,2,figsize=(7.12,2.72),gridspec_kw={"width_ratios":[1.05,1]})
x=np.arange(3);off=.235
for i,(n,c) in enumerate(zip(pols,colors)):
 ax[0].bar(x+(i-1)*off,np.asarray(rows)[:,i],width=off*.89,color=c,label=n,linewidth=.4,edgecolor=c)
ax[0].set_xticks(x,lab);ax[0].set_xlabel(r"Interference correlation time $\tau$ (ms)")
ax[0].set_ylabel("Mean miss risk (ppm)")
ax[0].set_title("(a) Held-out risk",loc="left",fontweight="semibold")
ax[0].grid(axis="y",alpha=.2);ax[0].set_axisbelow(True);ax[0].set_ylim(bottom=0,top=max(np.ravel(rows))*1.35)
ax[0].legend(frameon=False,loc="upper left",ncol=3,fontsize=7,handlelength=1.2,columnspacing=.8)
# Horizontal forest positions deliberately in the same tau order top->bottom.
y=np.arange(3)
ax[1].axvline(0,color="#434b52",lw=.9,ls="--")
for j,r in df.iterrows():
 ax[1].hlines(j,r.lo,r.hi,color="#a1b4b8",lw=4,alpha=.8,zorder=2)
 ax[1].hlines(j,r.history_lo,r.history_hi,color="#168477",lw=1.25,zorder=3)
 ax[1].plot(r.delta,j,"o",ms=4.6,color="#0b655d",zorder=4,markeredgecolor="white",markeredgewidth=.4)
 ax[1].plot([r.lo,r.hi],[j,j],"|",color="#6e9294",ms=6,mew=.8,zorder=2)
ax[1].annotate("CI crosses zero",xy=(df.iloc[0].delta,0),xytext=(-8,9),textcoords="offset points",ha="right",va="bottom",fontsize=7,color="#434b52")
ax[1].set_yticks(y,lab);ax[1].set_ylim(2.55,-.55)
ax[1].set_title("(b) Matched risk difference",loc="left",fontweight="semibold")
ax[1].set_xlabel("B5-R − B2-M (ppm)")
ax[1].set_ylabel(r"$\tau$ (ms)")
xl=min(df.lo.min(),0);xh=max(df.hi.max(),0);pad=.11*(xh-xl)
ax[1].set_xlim(xl-pad,xh+pad)
ax[1].grid(axis="x",alpha=.2);ax[1].set_axisbelow(True)
from matplotlib.lines import Line2D
ax[1].legend(handles=[Line2D([0],[0],color="#168477",lw=1.5,label="History only"),
 Line2D([0],[0],color="#a1b4b8",lw=4,label="History + bank")],loc="upper left",
 bbox_to_anchor=(0,-.27),frameon=False,fontsize=7,ncol=2,borderaxespad=0,columnspacing=.9,handlelength=1.6)
fig.subplots_adjust(left=.095,right=.987,bottom=.27,top=.9,wspace=.34)
for ext in ("png","pdf"):fig.savefig(HERE/f'Fig_Step3_Matched_AFH_Replay.{ext}',bbox_inches='tight',pad_inches=.06)
print(df.to_string(index=False))
