"""Verify unconditional chronological matrix vs independent full-event strata means."""
import numpy as np,csv
from pathlib import Path
P=Path(__file__).resolve().parent
ROOT=P.parents[1];qf=np.load(ROOT/'trajectory_step3/calibration/Q_tau8000.npz')
d=np.load(P/'direct_event.npz');F=qf['F'][1];Q=qf['Q'][1];lab=d['labels'];seq=d['sequences'];pi=np.array([.9,.1])
rows=[]
for i,ph in enumerate(d['phases']):
 for j,seqj in enumerate(seq[i]):
    state=np.broadcast_to(pi,(len(F[i]),2)).copy()
    conditional=np.ones((len(F[i]),len(lab)))
    for s,k in enumerate(seqj):
        state=np.einsum('bi,bij->bj',state,F[i,:,s,k,:,:])
        conditional *= Q[i,:,s,k,:][:,lab[:,s]]
    risk=float(state.sum(-1).mean()); rr=conditional.mean(0); empir=rr.mean()
    # Holding eval bank fixed, the independent full-event path draw yields an
    # unbiased conditional-label mean of the matrix risk.
    se=rr.std(ddof=1)/np.sqrt(len(rr));z=(empir-risk)/se if se else 0.
    rows.append(dict(phase=int(ph),case=j,matrix=risk,coarsened=empir,path_sampling_se=se,z=z,within_4sigma=bool(abs(z)<4)))
with (P/'matrix_coarsened_comparison.csv').open('w') as fp:
 w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows)
