#!/usr/bin/env python3
"""Post-hoc transparent uncoupled ch14 repeated-channel illustration.

Chosen after seeing fixed-atom heterogeneity, *not* an independent prespecified
test. Reuse already simulated direct outcomes once complete. For uncoupled
channel F_b=q_b P exactly; dynamic strata cannot alter its conditional PER.
"""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
from scipy.stats import beta
HERE=Path(__file__).resolve().parent
atom=HERE.parent/'kernel/groups/fixed_atom.npz'
z=np.load(atom,allow_pickle=False)
j=list(z['channels']).index(14)
x=z['errors'][:,:,j,0]
np.testing.assert_array_equal(x,z['errors'][:,:,j,1])
a=x.sum(axis=1);n=x.shape[1];q=a/n
components=788
def cp(c,n,alpha=.05):
    return 0. if c==0 else beta.ppf(alpha/2,c,n-c+1),1. if c==n else beta.ppf(1-alpha/2,c+1,n-c)
ci=np.array([cp(int(c),n,.05/components) for c in a])
def pred(v,law):
    if law=='shared':return np.mean(v**4)
    if law=='iid_bank':return np.mean(v)**4
    return v[int(law[5:])]**4
rows=[];pairs=[]
print('N fixed atom',n,'q',q,'simultaneous bounds',ci,
      'shared',pred(q,'shared'),'IID',pred(q,'iid_bank'))
for f in sorted(HERE.glob('direct_tau*.npz')):
    d=np.load(f,allow_pickle=False);t=int(f.stem.replace('direct_tau',''))
    np.testing.assert_array_equal(z['block_bank'],d['bank'])
    s=d['fixed_errors'][:,:,:,list(d['channels']).index(14)]
    N=len(s);labs={'shared':np.broadcast_to(d['shared_b'][:,None],s.shape[:2]),'iid_bank':d['iid_b'],**{f'fixed{b}':np.full(s.shape[:2],b) for b in range(3)}}
    outcomes={}
    for law,lab in labs.items():
        u=np.take_along_axis(s,lab[:,:,None],axis=2)[:,:,0].all(axis=1)
        outcomes[law]=u
        count=int(u.sum());lo,hi=cp(count,N)
        rows.append(dict(tau_us=t,channel_sequence='14-14-14-14',law=law,count=count,n_events=N,
           direct_risk=count/N,direct_ci95_lo=lo,direct_ci95_hi=hi,matrix_atom_risk=pred(q,law),
           matrix_cal_sim95_lo=pred(ci[:,0],law),matrix_cal_sim95_hi=pred(ci[:,1],law)))
    v=outcomes['shared'];w=outcomes['iid_bank'];ca=int((v&~w).sum());cb=int((w&~v).sum())
    l1,h1=cp(ca,N,.025);l2,h2=cp(cb,N,.025)
    pairs.append(dict(tau_us=t,n_events=N,shared_only=ca,iid_only=cb,direct_gap=(ca-cb)/N,paired_ci95_lo=l1-h2,
         paired_ci95_hi=h1-l2,matrix_gap=pred(q,'shared')-pred(q,'iid_bank'),
         matrix_gap_cal_sim95_lo=pred(ci[:,0],'shared')-pred(ci[:,1],'iid_bank'),
         matrix_gap_cal_sim95_hi=pred(ci[:,1],'shared')-pred(ci[:,0],'iid_bank')))
    d.close()
if rows:
    r=pd.DataFrame(rows);g=pd.DataFrame(pairs)
    r.to_csv(HERE/'uncoupled_block_diagnostic.csv',index=False,float_format='%.17g')
    g.to_csv(HERE/'uncoupled_block_gap.csv',index=False,float_format='%.17g')
    print(r.to_string(index=False));print(g.to_string(index=False))
