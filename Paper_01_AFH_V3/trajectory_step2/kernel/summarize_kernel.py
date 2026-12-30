"""Audit final checkpoint and report actual dimensions, invariants and widths."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
z=np.load(HERE/'waveform_kernels.npz',allow_pickle=False)
out={}
for mode in ('iid','fixed'):
    F=z[mode+'_F'];lo=z[mode+'_F_lo'];hi=z[mode+'_F_hi']
    sl=z[mode+'_F_sim_lo'];sh=z[mode+'_F_sim_hi']
    taus=z[mode+'_taus'];ch=z[mode+'_channels']
    P=np.stack([np.load(HERE/f'{mode}_tau{int(t)}.npz')['P'] for t in taus])
    P=P[:,None] if mode=='iid' else P[None,:,None]
    assert np.all(F>=0) and np.max(F-P)<5e-15 and np.max(F.sum(-1))<=1+5e-15
    assert np.all(sl<=lo+5e-15) and np.all(hi<=sh+5e-15)
    assert np.all(lo<=F+5e-15) and np.all(F<=hi+5e-15)
    assert np.all(sl>=0) and np.max(sh-P)<5e-15
    width=(hi-lo).sum(-1);sw=(sh-sl).sum(-1)
    out[mode]=dict(shape=list(F.shape),n_matrices=F.size//4,
        minimum_entry=float(F.min()),maximum_entry=float(F.max()),
        maximum_excess_over_P=float(np.max(F-P)),
        maximum_row_sum=float(F.sum(-1).max()),
        row95_width_min_median_max=np.quantile(width,[0,.5,1]).tolist(),
        simultaneous95_row_width_min_median_max=np.quantile(sw,[0,.5,1]).tolist(),
        taus_us=taus.tolist(),channels=ch.tolist())
    for ts in taus:
       kf=np.load(HERE/f'{mode}_tau{int(ts)}.npz')
       assert np.all(kf['dynamic_trials']==512)
       assert int(kf['atom_trials'])==(32768 if mode=='iid' else 2048)
total=0;zero_grid=0;maxj=0
for fn in sorted((HERE/'groups').glob('*_tau*.npz')):
    q=np.load(fn);j=q['jumps'];n=len(j);nn=np.isfinite(j).sum(1)
    assert n==512 and np.all(nn>=1)
    assert np.all((~np.isfinite(j[:,1:]))|(j[:,1:]>j[:,:-1]))
    assert np.all((~np.isfinite(j))|((j>0)&(j<=570)))
    assert np.all((int(q['x'])^(nn%2))==int(q['s']))
    total+=n;zero_grid+=int(q['invisible']);maxj=max(maxj,int(nn.max()))
assert total==10240
out['dynamic_paths']=dict(total=total,invisible_grid_actual_jump_paths=zero_grid,max_jumps=maxj,
    valid_strictly_chronological=True)
out['runtime']=json.loads((HERE/'metadata.json').read_text())['elapsed_s']
out['seeded_block_examples']={}
for k in (1,8,14,29):
    j=np.flatnonzero(z['fixed_channels']==k)[0]
    out['seeded_block_examples'][str(k)]=z['fixed_F'][:,0,j].sum(-1).tolist()
out['raw_kernel_sha256']=hashlib.sha256((HERE/'waveform_kernels.npz').read_bytes()).hexdigest()
(HERE/'kernel_checkpoint_summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
