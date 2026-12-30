"""Illustrative, actual continuous CTMC sample, selected only on trajectory geometry."""
from pathlib import Path
import sys,json,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step1/ctmc'))
sys.path.insert(0,str(ROOT/'trajectory_step1/waveform'))
from ctmc_paths import CTMCBatch,SAMPLE_TIMES_US
from trajectory_phy import TrajectoryPHY,BOUNDARY_TIMES_US
z=np.load(ROOT/'trajectory_step1/ctmc/ctmc_tau250_x0.npz')
match=np.flatnonzero((z['DATA_jumps']>=4)&(z['exact_U']>=.12)&(z['exact_U']<=.55))
if not len(match):
    match=np.flatnonzero((z['DATA_jumps']>=3)&(z['exact_U']>=.12)&(z['exact_U']<=.55))
i=int(match[0])
batch=CTMCBatch(.1,250,0,z['forward_jumps_us'][i:i+1],z['backward_distances_us'][i:i+1])
x=batch.states()[0]; U=float(z['exact_U'][i]); r=TrajectoryPHY()
# Normalized admitted interference variance at actual decision boundaries.
w=np.lib.stride_tricks.sliding_window_view(x.astype(float),81)[::8]@(r.h[::-1]**2)
w/=np.sum(r.h**2)
js=batch.forward_jumps_us[0]; js=js[np.isfinite(js)&(js<=565)]; t=np.r_[0.,js,565.]
states=np.r_[0,np.arange(1,len(js)+1)%2, len(js)%2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(2,1,figsize=(6.6,3.55),sharex=True,gridspec_kw={'height_ratios':[.85,1.45]},layout='constrained')
a,b=axs
a.fill_between(SAMPLE_TIMES_US,x,step='post',color='#cb4b3f',alpha=.18)
a.step(SAMPLE_TIMES_US,x,where='post',color='#b23a31',linewidth=1.6)
a.set_yticks([0,1],labels=['OFF','ON']);a.set_ylim(-.17,1.22);a.set_ylabel('Wi-Fi state')
a.set_title(f'Actual CTMC path,  $U={U:.3f}$',loc='right',pad=5)
b.plot(BOUNDARY_TIMES_US,w,color='#126782',lw=1.8,label='Trajectory-dependent')
b.axhline(U,ls='--',lw=1.6,color='#636363',label='DATA-average approximation')
b.set_ylabel('Normalized admitted\ninterference variance')
b.set_ylim(-.055,1.12);b.set_yticks([0,.5,1]);b.set_xlabel('Time relative to DATA start (µs)')
b.legend(loc='upper center',bbox_to_anchor=(.5,-.28),ncol=2,frameon=False)
for ax in axs:
    ax.axvspan(-5,0,fc='gray',alpha=.1,lw=0);ax.axvspan(560,565,fc='gray',alpha=.1,lw=0)
    ax.set_xlim(-5,565); ax.set_xticks([0,100,200,300,400,500,560])
    ax.grid(axis='y',color='.90',lw=.6);ax.spines[['top','right']].set_visible(False)
fig.savefig(HERE/'Fig_Trajectory_PER_Model.pdf',bbox_inches='tight',pad_inches=.04)
fig.savefig(HERE/'Fig_Trajectory_PER_Model.png',dpi=300,bbox_inches='tight',pad_inches=.04)
(HERE/'trajectory_figure_provenance.json').write_text(json.dumps({'sample_index_zero_based':i,'source':'ctmc_tau250_x0.npz','selection':'first path with >=4 payload jumps and 0.12<=U<=0.55, otherwise >=3','tau_us':250,'p':.1,'DATA_jumps':int(z['DATA_jumps'][i]),'U':U,'admitted_fraction':float(z['admitted_fraction'][i]),'forward_jumps_us':js.tolist()},indent=2))
print((HERE/'trajectory_figure_provenance.json').read_text())
