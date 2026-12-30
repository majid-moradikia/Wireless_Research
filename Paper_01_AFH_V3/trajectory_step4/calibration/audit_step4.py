"""Independent persisted-bank count, path, nesting, and kernel audit."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
from calibrate_step4 import (BANKS,MASTER,TAU,NA,ND,LA,LD,NS,NK,PHASES,make_blocks,rng,sha,atomic_json,P)

def Pmat(t):
    pi=np.array([.9,.1]);return (1-np.exp(-t/TAU))*np.tile(pi,(2,1))+np.exp(-t/TAU)*np.eye(2)

def independent_F(q):
    W=Pmat(570);tail=Pmat(430);target=Pmat(1000);F=np.zeros(q.shape[:-1]+(2,2));off=np.exp(-np.array([.1,.9])*570/TAU)
    for x in (0,1):
        for y in (0,1):
            F[...,x,y]=off[x]*q[...,x]*tail[x,y]
            for z in (0,1):
                w=W[x,z]-(off[x] if x==z else 0.)
                assert w>=0
                F[...,x,y]+=w*q[...,2+2*x+z]*tail[z,y]
    assert (F>=0).all() and (F<=target+5e-15).all() and (F.sum(-1)<=1+5e-15).all()
    return F,target

def audit_bank(label):
    bid,B=BANKS[label];meta=json.loads((HERE/f'metadata_{label}.json').read_text())
    for name,h in meta['file_hashes'].items():assert sha(HERE/name)==h
    # Input source hashes must be stable since bank generation.
    for name,h in meta['source_hashes'].items():assert sha(ROOT/name)==h
    atompath=HERE/f'atom_{label}.npz';dynpath=HERE/f'dynamic_{label}_tau{TAU}.npz';qpath=HERE/f'Q_{label}_tau{TAU}.npz'
    a=np.load(atompath,allow_pickle=False);d=np.load(dynpath,allow_pickle=False);r=np.load(qpath,allow_pickle=False)
    bits=make_blocks(bid,B);active=r['active']
    for g in (a,d,r):
        np.testing.assert_array_equal(bits,g['blocks']);assert int(g['master_seed'])==MASTER and int(g['bank_id'])==bid
        np.testing.assert_array_equal(g['phase_quarters'],PHASES)
    if bid>0:
        assert int(a['atom_rng_role'])==4 and int(r['atom_rng_role'])==4
        assert str(a['atom_method'])==str(r['atom_method'])=='stationary_exact_banded_cholesky'
        assert str(a['atom_covariance_check_sha256'])==sha(HERE/'train_atom_covariance.json')==str(r['atom_covariance_check_sha256'])
    else:assert 'atom_rng_role' not in a.files
    assert r['atom_file_sha256']==sha(atompath) and r['dynamic_file_sha256']==sha(dynpath)
    ae=a['errors'];de=d['errors_active'];j=d['jumps'];stats=d['stats'];nb=np.isfinite(j).sum(-1)
    assert ae.shape==(3,B,NS,NK,2,NA) and de.shape==(3,B,NS,NK,4,ND)
    assert j.shape[:4]==(B,NS,4,ND) and nb.min()>=1
    assert np.all((~np.isfinite(j[...,1:]))|(j[...,1:]>j[...,:-1]))
    assert np.all((~np.isfinite(j))|((j>0)&(j<=570)))
    for z in range(4):
        x,y=divmod(z,2);assert np.all((x^(nb[...,z,:]%2))==y)
    assert not de[...,~active,:,:].any()
    np.testing.assert_array_equal(ae[...,~active,0,:],ae[...,~active,1,:])
    # Sorted jump bins have all even multiplicities iff sorted consecutive
    # pairs are equal, including right-hand infinity padding.
    bins=np.ceil(j.reshape(-1,j.shape[-1])*8)
    if bins.shape[-1]%2:bins=np.pad(bins,((0,0),(0,1)),constant_values=np.inf)
    inv=int(np.count_nonzero(np.all(bins[:,0::2]==bins[:,1::2],axis=1)))
    assert inv==int(stats[...,2].sum())
    counts=[];norms=[];details={}
    for postfix,na,nd in (('high',NA,ND),('low',LA,LD)):
        cc=np.empty((3,B,NS,NK,6),dtype=np.int64)
        n=np.empty_like(cc);n[...,:2]=na;n[...,2:]=nd
        for z in range(6):
            if z<2:cc[...,z]=np.count_nonzero(ae[...,z,:na],axis=-1)
            else:cc[...,z]=np.count_nonzero(de[...,z-2,:nd],axis=-1)
        for k in np.flatnonzero(~active):
            cc[...,k,:]=cc[...,k,0,None];n[...,k,:]=na
        np.testing.assert_array_equal(cc,r[f'counts_{postfix}']);np.testing.assert_array_equal(n,r[f'n_{postfix}'])
        q=cc/n;np.testing.assert_array_equal(q,r[f'Q_{postfix}'])
        F,target=independent_F(q)
        np.testing.assert_allclose(F,r[f'F_{postfix}'],atol=3e-15,rtol=5e-14)
        np.testing.assert_allclose(r['P'],target,atol=3e-15,rtol=3e-14)
        np.testing.assert_allclose(F[...,~active,:,:],q[...,~active,0,None,None]*target,atol=3e-15,rtol=5e-14)
        counts.append(cc);norms.append(n);details[postfix]={'max_F_difference_independent':float(np.max(abs(F-r[f'F_{postfix}']))),'F_max_row':float(F.sum(-1).max()),'F_min':float(F.min()),'unique_conditional_zero_fraction':float((cc[...,active,:]==0).mean()),'actual_uncoupled_unique_zero_fraction':float((cc[...,~active,0]==0).mean()),'Q_min':float(q.min()),'Q_max':float(q.max()),'F_matrices':int(F.size//4)}
    assert np.all(counts[0]>=counts[1]) and np.all(counts[0]-counts[1]<=norms[0]-norms[1])
    qh=r['Q_high'];ql=r['Q_low'];dd=abs(qh-ql)
    return {'bank':label,'blocks':B,'high_atom_paired_draws':B*NS*NA,'high_dynamic_paths':int(nb.size),'max_actual_jumps':int(nb.max()),'invisible_grid_dynamic_paths':inv,'nesting_verified':True,'matrix_bounds_and_count_reconstruction_verified':True,'phase_quarters':PHASES.tolist(),'high_low_Q_mean_abs_diff':float(dd.mean()),'high_low_Q_max_abs_diff':float(dd.max()),'resolution_diagnostics':details},bits

def main(labels):
    keys=[];bits_list=[];records=[]
    for group in labels:
        bid,B=BANKS[group]
        rep,bits=audit_bank(group);records.append(rep);bits_list.append(bits)
        for i in range(B):
            keys.append((1,bid,i))
            for s in range(NS):
                keys.append((4 if bid>0 else 3,bid,i,s,0,0))
                for z in range(2,6):
                    keys.extend([(2,bid,i,s,TAU,z),(3,bid,i,s,TAU,z)])
    assert len(set(keys))==len(keys)
    dig=[rng(*k).bit_generator.random_raw(2).tobytes() for k in keys];assert len(set(dig))==len(dig)
    b=np.concatenate(bits_list);old=np.load(ROOT/'trajectory_step3/calibration/blocks.npy').reshape(-1,b.shape[-1]);assert len(set(map(bytes,b)))==len(b) and not (set(map(bytes,b)) & set(map(bytes,old)))
    ds=[]
    # Descriptive check only, not a statistical proof of independent streams.
    for i in range(len(b)):
        for j in range(i+1,len(b)):ds.append(float((b[i]!=b[j]).mean()))
    out={'pass_all':True,'banks':records,'total_unique_new_guarded_blocks':len(b),'seed_key_and_initial_digest_uniqueness':True,'seed_keys':len(keys),'stage3_payload_overlap':False,'stage3_master_seed':78802415,'step4_master_seed':MASTER,'ones_fraction':float(b.mean()),'pairwise_hamming_fraction_min_mean_max':[float(min(ds)),float(np.mean(ds)),float(max(ds))] if ds else None}
    name='bank_audit.json' if set(labels)==set(BANKS) else 'bank_audit_'+'_'.join(labels)+'.json'
    atomic_json(HERE/name,out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--banks',nargs='+',choices=BANKS,default=list(BANKS));args=ap.parse_args();main(args.banks)
