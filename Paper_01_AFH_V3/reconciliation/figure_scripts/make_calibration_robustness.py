"""Private IEEE-style candidate figure: calibration sensitivity + exact direct test."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent.parent / "figures"; P=HERE.parent.parent / "trajectory_step4"
t=pd.read_csv(P/'replay/paired_all.csv')
m=t[t.comparison=='B5-R minus B2-M'].copy()
assert len(m)==7
groups=['old','train1','train2','train3']
direct=json.loads((P/'direct/direct_primary_result.json').read_text())
pred=json.loads((P/'direct/stationary_prediction.json').read_text())['new_high']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.major.width':.6,'ytick.major.width':.6,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),gridspec_kw={'width_ratios':[1.25,1]})
cols={'legacy':'#465c71','low':'#8c9cae','high':'#0e8379'}
labels={'legacy':'Primary training','low':'Train 64/16','high':'Train 256/64'}
ax[0].axvline(0,color='#454b52',lw=.8,ls='--')
for i,g in enumerate(groups):
    for r in m[m.group==g].itertuples():
        y=i+({'legacy':0,'high':-.12,'low':.12}[r.resolution])
        c=cols[r.resolution]
        lo=r.crossed_sensitivity_lo_ppm;hi=r.crossed_sensitivity_hi_ppm
        ax[0].hlines(y,lo,hi,lw=1.4,color=c)
        ax[0].plot([lo,hi],[y,y],marker='|',ms=4,linestyle='None',color=c,mew=.8)
        ax[0].plot(r.delta_ppm,y,marker={'legacy':'D','high':'o','low':'s'}[r.resolution],linestyle='None',
            ms=4.8,color=c,mec=c,markerfacecolor=c if r.match_within_1pp else 'white',zorder=3)
ax[0].set_yticks(range(4),['Primary lock','Bank 1','Bank 2','Bank 3']);ax[0].set_ylim(3.5,-.5)
ax[0].grid(axis='x',alpha=.2);ax[0].set_axisbelow(True);ax[0].set_xlabel('B5-R − B2-M (ppm)')
ax[0].set_title('(a) Independent training sensitivity',loc='left',fontweight='semibold')
ax[0].set_xlim(min(0,m.crossed_sensitivity_lo_ppm.min())-.35,max(0,m.crossed_sensitivity_hi_ppm.max())+.35)
handles=[Line2D([0],[0],marker=x,color=cols[r],lw=1,label=labels[r],ms=4) for r,x in [('legacy','D'),('low','s'),('high','o')]]
if not m.match_within_1pp.all():
    handles.append(Line2D([0],[0],marker='o',color='#465c71',markerfacecolor='white',lw=0,label='Unmatched',ms=4))
ax[0].legend(handles=handles,frameon=False,loc='upper left',bbox_to_anchor=(-.02,-.24),ncol=2,fontsize=6.4,handlelength=1.5,columnspacing=.9,borderaxespad=0)
# Direct exact ONE-sided confidence set vs finite held bank prediction.
U=direct['upper95_one_sided_ppm'];mu=direct['risk_ppm'];point=pred['point_ppm'];lo,hi=pred['approx_bank_t95_ppm']
ax[1].axvline(100,color='#97452d',ls='--',lw=1.1,label='100 ppm target')
ax[1].hlines(0,0,U,lw=2.7,color='#0e8379',alpha=.65)
ax[1].plot(U,0,'|',ms=8,mew=1.2,color='#0e8379')
ax[1].plot(mu,0,'o',ms=5,color='#0e8379',zorder=4)
ax[1].text(U, -.2,f'U95={U:.1f}',ha='center',va='bottom',fontsize=7,color='#0a6860')
ax[1].hlines(1,max(0,lo),hi,lw=1.2,color='#465c71');ax[1].plot(point,1,'D',ms=4.5,color='#465c71')
ax[1].set_yticks([0,1],['Direct CP (one-sided)','Kernel (approx.)'])
ax[1].set_ylim(1.50,-.52);ax[1].set_xlim(-2,max(100,U,hi)*1.13)
ax[1].grid(axis='x',alpha=.22);ax[1].set_axisbelow(True)
ax[1].set_xlabel('Mean synthetic miss risk (ppm)')
ax[1].set_title('(b) Fixed-policy mean reliability',loc='left',fontweight='semibold')
ax[1].legend(frameon=False,loc='upper left',bbox_to_anchor=(0,-.24),fontsize=7,handlelength=1.5,borderaxespad=0)
fig.subplots_adjust(left=.105,right=.985,bottom=.28,top=.9,wspace=.7)
for e in ('png','pdf'):fig.savefig(HERE/f'Fig_Step4_Calibration_Robustness.{e}',bbox_inches='tight',pad_inches=.07)
out=m[['group','resolution','factor','b5r_ppm','comparator_ppm','delta_ppm','delta_frac36_pp','match_within_1pp','crossed_sensitivity_lo_ppm','crossed_sensitivity_hi_ppm']]
out.to_csv(HERE/'Fig_Step4_Calibration_Robustness_data.csv',index=False,float_format='%.17g')
print(out.to_string(index=False))
