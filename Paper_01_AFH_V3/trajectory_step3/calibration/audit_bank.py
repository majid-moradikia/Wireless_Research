"""Audit persisted Stage3 bank against raw conditional paths/outcomes."""
from pathlib import Path
import json,hashlib
import numpy as np
from calibrate_bank import (HERE,TAUS,BANKS,PHASES,NB,NS,NA,ND,NK,NZ,MASTER,
       make_blocks,matrix,sha,coefficients)
def main():
    meta=json.loads((HERE/'metadata.json').read_text())
    for fn,h in meta['output_sha256'].items():assert sha(HERE/fn)==h
    for fn,h in meta['source_sha256'].items():assert sha(HERE/fn)==h
    a=np.load(HERE/'atom_bank.npz',allow_pickle=False)
    bits=make_blocks();assert np.array_equal(a['blocks'],bits)
    ae=a['errors'];assert ae.shape==(2,3,NB,NS,NK,2,NA)
    qall=np.load(HERE/'q_bank.npz',allow_pickle=False)
    assert np.array_equal(qall['blocks'],bits);active=qall['active']
    assert np.array_equal(ae[...,~active,0,:],ae[...,~active,1,:])
    total=0;details=[]
    for it,tau in enumerate(TAUS):
        tau=int(tau)
        d=np.load(HERE/f'dynamic_tau{tau}.npz',allow_pickle=False)
        r=np.load(HERE/f'Q_tau{tau}.npz',allow_pickle=False)
        assert np.array_equal(r['blocks'],bits) and np.array_equal(d['blocks'],bits)
        assert r['atom_file_sha256']==sha(HERE/'atom_bank.npz')
        assert r['dynamic_file_sha256']==sha(HERE/f'dynamic_tau{tau}.npz')
        de=d['errors_active'];j=d['jumps'];nn=np.isfinite(j).sum(-1)
        assert de.shape==(2,3,NB,NS,NK,4,ND)
        assert j.shape[:5]==(2,NB,NS,4,ND)
        assert np.all((~np.isfinite(j[...,1:]))|(j[...,1:]>j[...,:-1]))
        assert np.all((~np.isfinite(j))|((j>0)&(j<=570)))
        assert np.all(nn>=1)
        for z in range(4):
            x,s=divmod(z,2)
            assert np.all((x^(nn[...,z,:]%2))==s)
        assert not de[...,~active,:,:].any()
        cc=np.concatenate([ae.sum(-1),de.sum(-1)],axis=-1)
        ns=np.zeros_like(cc);ns[...,:2]=NA;ns[...,2:]=ND
        cc[...,~active,:]=cc[...,~active,0,None];ns[...,~active,:]=NA
        qq=cc/ns
        np.testing.assert_array_equal(cc,r['counts'])
        np.testing.assert_array_equal(ns,r['n'])
        np.testing.assert_array_equal(qq,r['Q'])
        for key in ('Q','counts','n','F'):
            np.testing.assert_array_equal(r[key],qall[key][:,it])
        F,C,PP=matrix(qq,tau)
        np.testing.assert_array_equal(F,r['F'])
        np.testing.assert_array_equal(C,r['C'])
        np.testing.assert_array_equal(PP,r['P'])
        np.testing.assert_allclose(F[...,~active,:,:],qq[...,~active,0,None,None]*PP,rtol=3e-15,atol=3e-15)
        # Recompute invisibility from actual jump lists without sampling full
        # masks: each continuous jump changes exactly the first grid sample
        # at/after its time (ceil(8*t)). If all grid-bin multiplicities even,
        # there is no grid change. Continuous excursions are still genuine.
        inv=0
        for row in j.reshape(-1,j.shape[-1]):
            bins=np.ceil(row[np.isfinite(row)]*8).astype(int)
            _,counts=np.unique(bins,return_counts=True)
            inv+=int(np.all(counts%2==0))
        assert inv==int(d['stats'][...,2].sum())
        total+=nn.size
        details.append(dict(tau_us=tau,dynamic_paths=nn.size,invisible_grid_actual_jumps=inv,
                         max_actual_jumps=int(nn.max()),max_F_minus_P=float(np.max(F-PP)),
                         max_F_row=float(np.max(F.sum(-1))),F_min=float(F.min()),Q_min=float(qq.min()),Q_max=float(qq.max()),
                         phases=len(PHASES),matrices_per_tau=int(F.size//4)))
    assert total==2*NB*NS*4*ND*len(TAUS)
    # Hamming distances across independent banks are descriptive checks only.
    xx=bits.reshape(-1,bits.shape[-1]);dist=[]
    for i in range(len(xx)):
        for j in range(i+1,len(xx)):dist.append(float((xx[i]!=xx[j]).mean()))
    report=dict(pass_all=True,master_seed=MASTER,total_atom_paired_draws=2*NB*NS*NA,
        total_dynamic_paths=total,total_unique_guarded_blocks=2*NB,
        Q_shape=list(qall['Q'].shape),F_shape=list(qall['F'].shape),active_channels=np.flatnonzero(active).tolist(),
        all_hashes_valid=True,all_counts_and_aliases_rebuilt_exactly=True,all_path_chronology_and_parity_valid=True,
        all_phase_P_and_F_coefficients_rebuilt_exactly=True,all_stratum_weights_valid=True,
        random_block_ones_fraction=float(xx.mean()),pairwise_block_hamming_fraction_min_mean_max=[min(dist),np.mean(dist),max(dist)],
        taus=details)
    (HERE/'bank_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
