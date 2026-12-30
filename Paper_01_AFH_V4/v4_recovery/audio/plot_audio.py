from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent
x=pd.read_csv(HERE/'audio_results.csv')
pols=['B0','B2-A','B2-M','B5-R']; clips=['speech_1272','speech_237','music_piano','music_band']; names=['Speech 1','Speech 2','Piano','Band']
colors=['#777777','#D89429','#2469A0','#9E3766']; marks=['x','^','s','o']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.0,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(7.05,3.02),gridspec_kw={'width_ratios':[1,1.15]})
p=pd.read_csv(HERE/'pattern_probabilities.csv').set_index('policy').loc[pols]; vals=np.c_[1-p.zero,p.multi]*100
for j in range(2):
    ax[0].bar(np.arange(4)+(j-.5)*.34,vals[:,j],width=.31,color=('#86a9c7' if j==0 else '#365b87'),edgecolor='#34495e',linewidth=.5,label=('At least one' if j==0 else 'At least two'),hatch=('', '///')[j])
ax[0].set_yscale('log');ax[0].set_ylim(1e-4,40);ax[0].set_xticks(range(4),pols);ax[0].set_ylabel('Window loss probability (%)');ax[0].set_title('(a) Loss counts in 208-event windows',loc='left',fontweight='bold');ax[0].legend(fontsize=7,frameon=False,loc='upper right');ax[0].grid(axis='y',which='major',alpha=.25);ax[0].set_axisbelow(True)
for k,pol in enumerate(pols):
    q=x[x.policy==pol].set_index('clip').loc[clips]
    ax[1].errorbar(np.arange(4)+(k-1.5)*.13,1e6*q.estimate,yerr=2e6*q.residual_mc_se,fmt=marks[k],color=colors[k],ms=4.9,capsize=2,linewidth=.8,markerfacecolor=colors[k] if pol!='B2-M' else 'white',label=pol)
ax[1].set_yscale('log');ax[1].set_ylim(10,2500);ax[1].set_xticks(range(4),names);ax[1].set_ylabel('Expected normalized PCM error ($\\times 10^6$)');ax[1].set_title('(b) Native LC3 concealment distortion',loc='left',fontweight='bold');ax[1].grid(axis='y',which='major',alpha=.25);ax[1].set_axisbelow(True);ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=7,frameon=False,ncol=4,columnspacing=.9,handletextpad=.4)
fig.subplots_adjust(left=.088,right=.985,bottom=.23,top=.90,wspace=.39)
fig.savefig(HERE/'Fig_V4_LC3_replay.pdf',bbox_inches='tight',pad_inches=.035)
fig.savefig(HERE/'Fig_V4_LC3_replay.png',dpi=200,bbox_inches='tight',pad_inches=.035)
