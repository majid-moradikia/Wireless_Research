#!/usr/bin/env python3
"""Vector results figures for Section VI-C, from independently verified archive summaries.
Run recompute_vic.py first; no simulations or map selection are performed."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
m=pd.read_csv(here/"matched_persistence_verified.csv").sort_values("tau_us")
s=pd.read_csv(here/"sensitivity_verified.csv").set_index("case")
assert list(m.tau_us)==[250,2000,8000]
assert set(s.index)==set(["nominal","low_p","high_p","short_tau","long_tau","fade_error","switch_current","switch_delayed","gamma","high_load"])
assert m.p_holm.notna().sum()==2 and (m.p_holm<.05).sum()==1
assert (s.p_holm<.05).sum()==4 and pd.isna(s.loc["nominal","p_holm"])
assert (abs(m.delta_frac36_pp)<.03).all()
matplotlib.rcParams.update({
 "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":8,
 "axes.labelsize":8,"axes.titlesize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":8,
 "axes.unicode_minus":False,"pdf.fonttype":42,"ps.fonttype":42,
 "axes.linewidth":.65,"xtick.major.width":.55,"xtick.major.size":2.8,
 "ytick.major.width":.55,"ytick.major.size":2.8,
 "text.color":"#20262b","axes.labelcolor":"#20262b","axes.edgecolor":"#50565b",
 "xtick.color":"#40474b","ytick.color":"#40474b","savefig.facecolor":"white","hatch.linewidth":.85})
blue="#246c89";orange="#b15c24";gray="#50565b";light_orange="#f6ece4";grid="#c6cfd3"
def signstr(x,nd=2):
    # Explicit minus sign, consistent precision.
    return ("−" if x<0 else "+")+f"{abs(x):.{nd}f}"
def save(fig,name):
    fig.savefig(here/(name+".pdf"));fig.savefig(here/(name+".png"),dpi=400)
    plt.close(fig)

# Matched persistence: aligned policy rates, contrasts, and exact numerical balance.
fig=plt.figure(figsize=(7.1,2.62),facecolor="white")
a=fig.add_axes([.106,.238,.232,.682])
b=fig.add_axes([.389,.238,.228,.682])
c=fig.add_axes([.665,.238,.319,.682])
Y=np.array([0,1.2,2.4])
for ax in [a,b,c]:
 ax.set_ylim(3.0,-.60);ax.set_yticks(Y)
 ax.tick_params(axis="y",length=0)
 ax.spines[["top","right","left"]].set_visible(False)
 for h in [.6,1.8]:ax.axhline(h,lw=.35,color="#d4dadd",zorder=0)
a.set_yticklabels(["0.25 ms","2 ms","8 ms"],fontweight="bold")
a.set_xlim(0,26);a.set_xticks([0,5,10,15,20,25])
a.set_title("(a) Expected misses",loc="left",fontweight="bold",pad=7)
a.set_xlabel("Misses per million payloads",labelpad=4)
a.grid(axis="x",lw=.4,color=grid,alpha=.72,zorder=0)
defs=[("B2-A","b2a_ppm",orange,orange,None),("B2-M","b2m_ppm",light_orange,orange,"////"),("B5-R","b5r_ppm",blue,blue,None)]
for j,(lab,k,fc,ec,hatch) in enumerate(defs):
 ys=Y+[-.24,0,.24][j];xs=m[k].to_numpy()
 a.barh(ys,xs,height=.18,color=fc,edgecolor=ec,hatch=hatch,linewidth=.65,zorder=3)
 for x,y in zip(xs,ys):a.text(x+.38,y,f"{x:.2f}",ha="left",va="center",fontsize=6.8)
b.tick_params(labelleft=False);b.set_xlim(-4.7,.85);b.set_xticks([-4,-3,-2,-1,0])
b.set_title("(b) Paired difference",loc="left",fontweight="bold",pad=7)
b.set_xlabel("B5-R − B2-M (ppm)",labelpad=4)
b.grid(axis="x",lw=.4,color=grid,alpha=.72,zorder=0)
b.axvline(0,color=gray,lw=1,ls=(0,(4,3)),zorder=1)
for i,r in enumerate(m.itertuples()):
 f=bool(r.p_holm<.05);marker="s" if r.tau_us==2000 else "o"
 b.errorbar(r.delta_ppm,Y[i],xerr=[[r.delta_ppm-r.lo_ppm],[r.hi_ppm-r.delta_ppm]],
       fmt=marker,mfc=blue if f else "white",mec=blue,mew=1.0 if r.tau_us==250 else 1.2,markersize=2.35 if r.tau_us==250 else 4.4,
       ecolor=blue,elinewidth=1.25,capsize=1.8 if r.tau_us==250 else 2.5,capthick=1.05,zorder=4)
 if r.tau_us==250:
  b.text(-.11,Y[i]+.24,signstr(r.delta_ppm,3),ha="right",va="top",fontsize=7.1,color=blue)
  b.text(-.11,Y[i]+.43,"["+signstr(r.lo_ppm,3)+", "+signstr(r.hi_ppm,3)+"]",ha="right",va="top",fontsize=6.6,color=blue)
 else:
  b.text(r.delta_ppm,Y[i]+.25,signstr(r.delta_ppm,3),ha="center",va="top",fontsize=7.1,color=blue)
# Table-like numerical balance avoids misleading bars for almost identical percentages.
c.set_title("(c) Held exclusion balance",loc="left",fontweight="bold",pad=7)
c.set_xlim(0,1);c.set_xticks([]);c.tick_params(labelleft=False)
c.spines[["bottom"]].set_visible(False)
xx=[.09,.36,.62,.88]
headers=["Factor λ","B2-M (%)","B5-R (%)","Δ (pp)"]
for x,l,col in zip(xx,headers,["#20262b",orange,blue,"#20262b"]):
 c.text(x,-.40,l,ha="center",va="center",fontsize=7.0,fontweight="bold",color=col)
for i,r in enumerate(m.itertuples()):
 vals=[f"{r.factor:.2f}",f"{100*r.b2m_frac36:.2f}",f"{100*r.b5r_frac36:.2f}",signstr(r.delta_frac36_pp,3)]
 for x,v in zip(xx,vals):c.text(x,Y[i]+.04,v,ha="center",va="center",fontsize=8.2,fontweight="medium")
c.axhline(-.22,lw=.6,color="#acb6ba",zorder=0)
c.text(.50,2.99,"All mean gaps < 0.03 pp (tolerance: 1 pp)",ha="center",va="top",fontsize=7.0)
fig.legend(handles=[Patch(facecolor=fc,edgecolor=ec,hatch=hatch,label=lab,linewidth=.65) for lab,k,fc,ec,hatch in defs],loc="lower center",bbox_to_anchor=(.41,.006),ncol=3,frameon=False,fontsize=7.6,handlelength=1.45,handleheight=.85,columnspacing=2.0,handletextpad=.5)
save(fig,"Fig_VIC_Matched")
# Sensitivity: labels/absolute values + paired forest + numeric risk and exclusion differences.
# Last row uses a separate linear x-axis because its large phase error would compress all other CIs.
fig=plt.figure(figsize=(7.1,3.53),facecolor="white")
main=fig.add_axes([.423,.277,.329,.631],facecolor="none")
phase=fig.add_axes([.423,.099,.329,.073],facecolor="none")
order=["nominal","low_p","high_p","short_tau","long_tau","switch_current","switch_delayed","gamma","high_load"]
labels={"nominal":"Nominal (matched)","low_p":"Assume occupancy 5%","high_p":"Assume occupancy 15%",
 "short_tau":"Assume persistence 1 ms","long_tau":"Assume persistence 4 ms","switch_current":"Switching, current regime",
 "switch_delayed":"Switching, 500 ms old","gamma":"Erlang-2 ON times","high_load":"Known occupancy 25%",
 "fade_error":"Phase assumption +15°"}
for ax in [main,phase]:
 ax.spines[["top","right","left"]].set_visible(False)
 ax.tick_params(axis="y",left=False,labelleft=False)
 ax.grid(axis="x",lw=.4,color=grid,alpha=.75,zorder=1)
main.set_ylim(8.5,-.5);main.set_xlim(-10,4.5);main.set_xticks([-10,-8,-6,-4,-2,0,2,4]);main.set_yticks([])
main.axvline(0,color=gray,lw=1,ls=(0,(4,3)),zorder=2)
phase.set_ylim(.5,-.5);phase.set_xlim(20,40);phase.set_xticks([20,25,30,35,40]);phase.set_yticks([])
def fig_y(ax,y):
 return fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
def displayrow(ax,case,y):
 r=s.loc[case]
 isref=case=="nominal";filled=not isref and r.p_holm<.05
 color=gray if isref else (blue if r.delta_ppm<0 else orange)
 marker="D" if isref else "o"
 ax.errorbar(r.delta_ppm,y,xerr=[[r.delta_ppm-r.lo_ppm],[r.hi_ppm-r.delta_ppm]],fmt=marker,
     mfc=color if (filled or isref) else "white",mec=color,mew=1.2,markersize=4.5,
     ecolor=color,elinewidth=1.15,capsize=2.3,capthick=.9,zorder=5)
 fy=fig_y(ax,y)
 for x,val,ha,weight,col in [
     (.019,labels[case],"left","bold" if isref else "normal","#20262b"),
     (.292,f"{r.b2m_ppm:.2f}","right","normal","#20262b"),
     (.388,f"{r.b5r_ppm:.2f}","right","normal","#20262b"),
     (.826,signstr(r.delta_ppm,2),"right","bold" if filled else "normal",color),
     (.979,signstr(r.delta_frac36_pp,3),"right","normal","#20262b")]:
  fig.text(x,fy,val,ha=ha,va="center",fontsize=8.0,fontweight=weight,color=col)
for i,case in enumerate(order):
 if i%2==0:
  ya,yb=sorted([fig_y(main,i-.47),fig_y(main,i+.47)])
  fig.add_artist(Rectangle((.013,ya),.974,yb-ya,transform=fig.transFigure,facecolor="#f3f6f7",edgecolor="none",zorder=-1))
 displayrow(main,case,i)
# Separate phase row: matching labels and table values, clearly independent x scale.
ya,yb=sorted([fig_y(phase,-.46),fig_y(phase,.46)])
fig.add_artist(Rectangle((.013,ya),.974,yb-ya,transform=fig.transFigure,facecolor="#f3f6f7",edgecolor="none",zorder=-1))
displayrow(phase,"fade_error",0)
# Column headers. Color ties absolute-rate columns to other figures.
fig.text(.019,.939,"Condition",ha="left",va="bottom",fontsize=8.4,fontweight="bold")
fig.text(.292,.939,"B2-M",ha="right",va="bottom",fontsize=7.8,fontweight="bold",color=orange)
fig.text(.388,.939,"B5-R",ha="right",va="bottom",fontsize=7.8,fontweight="bold",color=blue)
fig.text(.5875,.939,"Paired difference (ppm)",ha="center",va="bottom",fontsize=8.4,fontweight="bold")
fig.text(.826,.939,"Mean Δ",ha="right",va="bottom",fontsize=8.0,fontweight="bold")
fig.text(.979,.939,"Excl. Δ (pp)",ha="right",va="bottom",fontsize=8.0,fontweight="bold")
fig.add_artist(Line2D([.015,.987],[.918,.918],color="#a8b1b6",lw=.65,transform=fig.transFigure))
fig.text(.585,.202,"Phase mismatch: separate scale",ha="center",va="center",fontsize=7.1,fontweight="bold")
fig.text(.588,.010,"B5-R − B2-M",ha="center",va="bottom",fontsize=8.0)
save(fig,"Fig_VIC_Sensitivity")
print("Saved matched-persistence and sensitivity figures (asserted 3 persistence + 10 sensitivity rows).")
