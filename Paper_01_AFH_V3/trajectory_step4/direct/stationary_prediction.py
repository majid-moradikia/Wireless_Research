"""Independent matrix-based stationary mean prediction for frozen Step3 B5-R.
Same target as direct primary event sampling, but conditional on finite Q bank;
different from Stage3/4 common realized-history risk.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
ARCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz'
OLD=ROOT/'trajectory_step3/calibration/Q_tau8000.npz'
NEW=HERE.parent/'calibration/Q_eval_tau8000.npz'
def weights():
    data=np.load(ARCH); A=data['active'][:,:,data['policies'].tolist().index('B5-R')]
    assert A.shape==(7,3,32,6000)
    counts=np.zeros((3,37**4),np.int64)
    for uid in range(7):
        plan=C.plan_for(uid+1,False); codes=C.encode(plan)
        for p in range(3):
            sel=codes[A[uid,p],C.INDICES]
            counts[p]+=np.bincount(sel.ravel(),minlength=37**4)
    np.testing.assert_array_equal(counts.sum(1),7*32*6000)
    return counts
def eval_bank(f,count):
    # Direct exact product for each selected distinct hop tuple and block.
    bb=len(f[0]);rows=np.zeros((3,bb));phase_points=[]
    for p in range(3):
        nz=np.flatnonzero(count[p]);cnt=count[p,nz]
        h=np.array(np.unravel_index(nz,(37,)*4)).T
        for a in range(0,len(h),2048):
            h0=h[a:a+2048];n=len(h0);state=np.broadcast_to(C.PI,(n,bb,2)).copy()
            for s in range(4):
                # independent explicit sequential propagation (not pair LUT).
                F=f[p,:,s,:,:,:][:,h0[:,s],:,:].transpose(1,0,2,3)
                state=np.einsum('hbi,hbij->hbj',state,F,optimize=False)
            loss=state.sum(-1)
            rows[p]+=np.einsum('h,hb->b',cnt[a:a+n],loss,optimize=False)
        rows[p]/=count[p].sum()
    values=rows.mean(0)*1e6; point=values.mean(); se=values.std(ddof=1)/np.sqrt(bb)
    crit=t.ppf(.975,bb-1)
    return dict(n_blocks=bb,point_ppm=float(point),bank_se_ppm=float(se),approx_bank_t95_ppm=[float(point-crit*se),float(point+crit*se)],
                phase_points_ppm=(rows.mean(1)*1e6).tolist(),block_ppm=values.tolist(),distinct_sequence_counts=np.count_nonzero(count,axis=1).tolist())
def main():
    t0=time.monotonic()
    count=weights()
    np.savez_compressed(HERE/'stationary_sequence_weights.npz',counts=count)
    f0=np.load(OLD)['F'][1]
    res={'old_stage3_eval':eval_bank(f0,count)}
    print('OLD',res['old_stage3_eval']['point_ppm'],flush=True)
    while not NEW.is_file():time.sleep(2)
    z=np.load(NEW)
    for key in ('high','low'):
        F=z[f'F_{key}'];res[f'new_{key}']=eval_bank(F,count);print(key,res[f'new_{key}']['point_ppm'],flush=True)
    res.update(scope='stationary CTMC mean over all fixed Stage3 B5-R offered positions, finite eval bank; not direct outcome and no per-window certificate',
               eval_file_sha256=C.sha(NEW),schedule_sha256=C.sha(ARCH),elapsed_s=time.monotonic()-t0)
    (HERE/'stationary_prediction.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
