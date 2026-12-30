#!/usr/bin/env python3
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.ticker import ScalarFormatter,MultipleLocator
P=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.labelsize':8.1,'axes.titlesize':8.4,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':7.3,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.grid':True,'grid.color':'#D9DEE5','grid.linewidth':.45,'axes.axisbelow':True})
C={'B0':'#5A6472','B1':'#8F6B26','B2':'#BF6C35','B3':'#177A77','B2-K36':'#6A507F','B3-K36':'#1B293C','B1-A':'#8F6B26','B2-A':'#BF6C35','B2-M':'#796395','B3-Direct':'#8A9CB5','B5-R':'#177A77'}
def fig_static():
 s=pd.read_csv(P/'static_summary.csv');s=s[s.gate==1];r=pd.read_csv(P/'static_same_map_replay.csv')
 f,ax=plt.subplots(1,2,figsize=(7.05,2.8),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
 for p,m,ls in [('B0','o','-'),('B1','v','-'),('B2','s','-'),('B3','D','-'),('B2-K36','^','--'),('B3-K36','x','--')]:
  q=s[s.policy==p];ax[0].plot(q.horizon,q.held_common_pass/65536*100,marker=m,ms=4,lw=1.15,ls=ls,color=C[p],label=p)
 ax[0].set(xticks=[10,50,100,200],ylim=(71,100.7),xlabel='Forecast horizon (events)',ylabel='Held coverage across starts (%)',title='(a) Exhaustive activation-counter scan');ax[0].legend(ncol=2,loc='lower left',frameon=True,framealpha=.97,borderpad=.45,columnspacing=.9,handlelength=1.8)
 a=ax[1];xs=r.held_replay_ppm
 a.scatter(xs,r.train_rf_ppm,s=15,edgecolors='white',linewidth=.2,color=C['B2'],alpha=.73,label='RF reset',marker='o')
 a.scatter(xs,r.train_chron_ppm,s=15,edgecolors='white',linewidth=.2,color=C['B3'],alpha=.73,label='Ordered',marker='D')
 mx=max(r.held_replay_ppm.max(),r.train_chron_ppm.max(),r.train_rf_ppm.max());ticks=[0,1,10,100]
 if mx>=1000:ticks.append(1000)
 a.plot([0,mx*1.18],[0,mx*1.18],color='#737D89',ls=':',lw=.9,label='Equal')
 a.set(xscale='symlog',yscale='symlog',xlim=(-.15,mx*1.18),ylim=(-.15,mx*1.18),xlabel='Held path-conditioned replay (ppm)',ylabel='Training prediction (ppm)',title='(b) Same-map prediction (97 pairs)',xticks=ticks,yticks=ticks)
 a.xaxis.set_major_formatter(ScalarFormatter());a.yaxis.set_major_formatter(ScalarFormatter());a.legend(frameon=True,loc='upper left',framealpha=.97,handletextpad=.4,borderpad=.4)
 f.savefig(P/'Fig_V4_Static_Recovery.pdf',bbox_inches='tight',pad_inches=.025);plt.close(f)
def fig_dynamic():
 s=pd.read_csv(P/'adaptive_summary.csv');s=s[s.case.isin(['S0','S1','S2'])];f,ax=plt.subplots(1,2,figsize=(7.05,2.65),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
 pol=['B0','B1-A','B2-A','B2-M','B3-Direct','B5-R'];x=np.arange(3);w=.127
 for i,p in enumerate(pol):
  v=s[s.policy==p].set_index('case').loc[['S0','S1','S2']]
  ax[0].bar(x+(i-2.5)*w,v.mean_risk_ppm,width=w*.92,label=p,color=C[p],edgecolor='white',lw=.3)
 ax[0].set(xticks=x,xticklabels=['S0','S1','S2'],ylabel='Held forward risk (ppm)',title='(a) Expected delivery failure');ax[0].legend(ncol=2,loc='upper right',frameon=True,framealpha=.93,borderpad=.4,handlelength=1.2,columnspacing=.8)
 mk={'S0':'o','S1':'s','S2':'D'}
 for p in pol[1:]:
  v=s[s.policy==p].set_index('case').loc[['S0','S1','S2']];ax[1].plot(v.mean_exclusion*100,v.mean_changes,color=C[p],lw=.9,alpha=.7)
  for k,row in v.iterrows(): ax[1].scatter(row.mean_exclusion*100,row.mean_changes,color=C[p],marker=mk[k],s=26,lw=.4,edgecolor='white',zorder=3)
 ax[1].scatter([0],[0],color=C['B0'],marker='o',s=24)
 for k,m in mk.items():ax[1].scatter([],[],marker=m,color='#4F5966',s=21,label=k)
 ax[1].legend(ncol=3,loc='lower right',frameon=True,framealpha=.95,handletextpad=.25,columnspacing=.6)
 ax[1].set(xlabel='Reduced-map time (%)',ylabel='Map changes per minute',title='(b) Operating cost (same colors)')
 ax[1].set(xlim=(-1,34),ylim=(-1,38));f.savefig(P/'Fig_V4_Adaptive_Recovery.pdf',bbox_inches='tight',pad_inches=.025);plt.close(f)
def fig_stress():
 s=pd.read_csv(P/'adaptive_summary.csv');c=pd.read_csv(P/'adaptive_contrasts.csv');names=['low_p','high_p','short_tau','long_tau','fade_error','switch_current','switch_delayed','high_load'];labels=['Assume $p_X=0.05$','Assume $p_X=0.15$','Assume $\\tau_X=1$ ms','Assume $\\tau_X=4$ ms','Phase +15°','Switch: current','Switch: delayed','Actual $p_X=0.25$']
 d=c[c.comparison=='B5-R minus B2-M'].set_index('case').loc[names];f,ax=plt.subplots(1,2,figsize=(7.05,3.2),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained');y=np.arange(len(names))
 for i,p in enumerate(('B2-M','B5-R')):
  q=s[s.policy==p].set_index('case').loc[names];ax[0].scatter(q.mean_risk_ppm,y+(i-.5)*.22,c=C[p],s=31,marker=['s','o'][i],label=p)
  if i==1:
   r=s[s.policy=='B2-M'].set_index('case').loc[names]
   for j,(a,b) in enumerate(zip(r.mean_risk_ppm,q.mean_risk_ppm)):ax[0].plot([a,b],[j-.11,j+.11],color='#B0B8C2',lw=.7,zorder=0)
 ax[0].set(yticks=y,yticklabels=labels,xlabel='Held forward risk (ppm)',title='(a) Misspecified / changed conditions',xlim=(0,65));ax[0].invert_yaxis();ax[0].legend(frameon=True,loc='lower right',borderpad=.4)
 a=ax[1];a.axvline(0,color='#566373',lw=.85,ls='--')
 match=(d.exclusion_gap_pp.abs()<=1)&(d.change_gap_per_min.abs()<=1)
 for i,(_,r) in enumerate(d.iterrows()):
  a.errorbar(r.delta_ppm,i,xerr=[[r.delta_ppm-r.history_only_lo],[r.history_only_hi-r.delta_ppm]],color=C['B5-R'] if match.iloc[i] else '#596675',marker='o',ms=4.6,mfc=C['B5-R'] if match.iloc[i] else 'white',mec=C['B5-R'] if match.iloc[i] else '#596675',lw=.95,capsize=2)
 a.set(yticks=y,yticklabels=[],xlabel='B5-R minus B2-M (ppm)',title='(b) Paired history-only interval');a.invert_yaxis()
 a.plot([],[],marker='o',mfc='white',mec='#596675',color='#596675',lw=.8,label='Cost not matched');a.plot([],[],marker='o',color=C['B5-R'],lw=.8,label='Cost matched');a.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,borderpad=.4,handlelength=1.15,columnspacing=.9)
 f.savefig(P/'Fig_V4_Stress_Recovery.pdf',bbox_inches='tight',pad_inches=.025);plt.close(f)
if __name__=='__main__':fig_static();fig_dynamic();fig_stress()
