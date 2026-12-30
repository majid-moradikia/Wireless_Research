"""Loss/run probabilities for the exact fixed empirical event kernels used by LC3 replay."""
from pathlib import Path
import numpy as np, json
from lc3_markov import PI,T,rowmul
HERE=Path(__file__).resolve().parent
def stats(L):
    r=np.einsum('i,wnij->wn',PI,L)
    J=T-L
    w,N=L.shape[:2]
    # Probability hit at least one length-b run by direct positive absorption.
    out={'marginal_ppm':float(r.mean()*1e6),'expected_loss_count':float(r.sum(1).mean())}
    for b in (1,2,3):
        v=np.zeros((w,b,2));v[:,0]=PI
        hit=np.zeros(w)
        for j in range(N):
            hit+=rowmul(v[:,-1],L[:,j]).sum(1)
            a=np.zeros_like(v);a[:,0]=rowmul(v.sum(1),J[:,j])
            for u in range(b-1):a[:,u+1]=rowmul(v[:,u],L[:,j])
            v=a
        np.testing.assert_allclose(hit+v.sum((1,2)),1,atol=8e-14,rtol=0)
        out[f'run_{b}_prob']=float(hit.mean())
    # Count >=2 and >=3 by exact positive, saturated states.
    c=np.zeros((w,4,2));c[:,0]=PI
    for j in range(N):
        a=np.zeros_like(c);a[:,0]=rowmul(c[:,0],J[:,j])
        for u in (1,2):a[:,u]=rowmul(c[:,u],J[:,j])+rowmul(c[:,u-1],L[:,j])
        a[:,3]=rowmul(c[:,3],T)+rowmul(c[:,2],L[:,j])
        c=a
    np.testing.assert_allclose(c.sum((1,2)),1,atol=8e-14,rtol=0)
    out['count_zero']=float(c[:,0].sum(1).mean())
    out['count_one']=float(c[:,1].sum(1).mean())
    out['count_ge2']=float(c[:,2:].sum((1,2)).mean())
    out['count_ge3']=float(c[:,3].sum(1).mean())
    return out
if __name__=='__main__':
    z=np.load(HERE/'audio_event_kernels.npz')
    o={}
    for p,L in zip(z['policies'],z['L']):
        r=np.einsum('i,wnij->wn',PI,L)
        o[str(p)]={'chronological':stats(L),'matched_marginal_independent_events':stats(r[...,None,None]*T)}
    (HERE/'burst_window_results.json').write_text(json.dumps(o,indent=2)+'\n')
    print(json.dumps(o,indent=2))
