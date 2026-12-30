"""Runnable checkpoint: fixed block bank first, IID all37 second.
No full historical policy replay. Data/seed/version recorded.
"""
from pathlib import Path
import argparse,csv,json,hashlib,sys,time
import numpy as np
from trajectory_kernel import (HERE,ROOT,TrajectoryPHY,KernelReceiver,conditional_paths,assemble_kernel,
    MASK_SAMPLES,L,modem,stratum_weights,transition,generate_holds,cp,STATE_TIMES_US,DELTA_US,SUPPORT_US)
P=.1; TAUS=np.array([250.,2000.,8000.]); FIXED_TAUS=TAUS[:2]
FIXED_CH=np.array([1,3,4,5,8,9,14,28,29],int)
IID_CH=np.arange(37)
MASTER=784331; BLOCK_SEED=84213
LABELS=np.array(['zero_run','alternating','seeded_random'])
BANK=np.vstack([np.zeros(L+2*modem.GUARD,np.uint8),
 np.arange(L+2*modem.GUARD,dtype=np.uint8)%2,
 np.random.default_rng(BLOCK_SEED).integers(0,2,L+2*modem.GUARD,dtype=np.uint8)])
# Conservative count every atom/dynamic conditional q cell even aliases.
COMPONENTS=37*(2+3*2*2)+3*len(FIXED_CH)*(2+2*2*2)
assert COMPONENTS==788

def key_rng(*keys):return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,keys)]))
def save_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_iid_atom(rx):
    ep=ROOT/'trajectory_step1/endpoints'
    meta=json.loads((ep/'metadata.json').read_text())
    n=meta['analysis_packets']
    if n!=32768 or meta['sources']!=rx.input_hashes():raise AssertionError('atom provenance mismatch')
    aa=np.zeros((1,37,2),int);seen=set()
    with (ep/'endpoint_calibration.csv').open() as f:
        for row in csv.DictReader(f):
            k=int(row['channel']);x=int(row['state'])
            if (k,x) in seen or int(row['trials'])!=n:raise AssertionError('atom duplicate/count')
            aa[0,k,x]=int(row['packet_errors']);seen.add((k,x))
    assert len(seen)==74
    np.testing.assert_array_equal(aa[0],np.load(ep/'endpoint_counts_32768.npy'))
    # Source counts are aggregated per channel/endpoint. No packet-level
    # association across state counts is imported, claimed or used.
    return aa,n,dict(path=str((ep/'endpoint_calibration.csv').relative_to(ROOT)),n=n,seed=meta['seed'],
                      counts_sha256=save_sha(ep/'endpoint_counts_32768.npy'),csv_sha256=save_sha(ep/'endpoint_calibration.csv'))

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--fixed-atom',type=int,default=2048)
    arg.add_argument('--dynamic',type=int,default=512)
    arg.add_argument('--batch',type=int,default=64)
    arg.add_argument('--resume',action='store_true')
    args=arg.parse_args();t0=time.monotonic()
    rx=TrajectoryPHY();active=rx.jscale>0
    np.save(HERE/'block_bank.npy',BANK)
    fixed=KernelReceiver(rx,BANK); iid=KernelReceiver(rx)
    groups=HERE/'groups';groups.mkdir(exist_ok=True)
    atomfile=groups/'fixed_atom.npz'
    if args.resume and atomfile.exists():
        zz=np.load(atomfile,allow_pickle=False)
        assert zz['errors'].shape==(3,args.fixed_atom,len(FIXED_CH),2)
        fixedac=zz['errors'].sum(axis=1)
    else:
        terr=fixed.simulate(np.ones((args.fixed_atom,MASK_SAMPLES),bool),FIXED_CH,key_rng(100),args.batch,pair_endpoints=True)
        fixedac=terr.sum(axis=1)
        np.savez_compressed(atomfile,errors=terr,channels=FIXED_CH,block_bank=BANK,seed_key=np.array([MASTER,100]))
    print('Fixed paired OFF/ON atoms',fixedac.shape,'N',args.fixed_atom,'elapsed',time.monotonic()-t0,flush=True)
    iidac,na,atom_meta=load_iid_atom(rx)
    fw=[];iw=[];stats=[]
    for mode,rec,channels,taus,ac,n_atom,mode_id in (
      ('fixed',fixed,FIXED_CH,FIXED_TAUS,fixedac,args.fixed_atom,1),
      ('iid',iid,IID_CH,TAUS,iidac,na,2)):
        for tau in taus:
            counts=np.zeros((rec.nb,len(channels),2,2),int)
            for x in (0,1):
                for s in (0,1):
                    fn=groups/f'{mode}_tau{int(tau)}_x{x}_s{s}.npz'
                    tt=time.monotonic()
                    if args.resume and fn.exists():
                        z=np.load(fn,allow_pickle=False)
                        assert z['errors'].shape==(rec.nb,args.dynamic,len(channels))
                        er=z['errors'];jumps=z['jumps'];proposed=int(z['proposed']);accepted=int(z['accepted']); invisible=int(z['invisible'])
                    else:
                        paths=conditional_paths(args.dynamic,x,s,P,tau,key_rng(mode_id,int(tau),x,s,11))
                        mask=paths.states()
                        assert np.all(mask[:,0]==x) and np.all(mask[:,-1]==s)
                        invisible=int(np.sum(np.all(mask[:,1:]==mask[:,:-1],axis=1)))
                        er=rec.simulate(mask,channels,key_rng(mode_id,int(tau),x,s,12),args.batch)
                        jumps=paths.jumps; proposed=paths.proposed;accepted=paths.accepted_before_truncation
                        np.savez_compressed(fn,errors=er,jumps=jumps,channels=channels,x=x,s=s,tau_us=tau,p=P,
                          proposed=proposed,accepted=accepted,invisible=invisible,mask_sample_times_us=STATE_TIMES_US,
                          seed_path=np.array([MASTER,mode_id,int(tau),x,s,11]),seed_receiver=np.array([MASTER,mode_id,int(tau),x,s,12]))
                    counts[:,:,x,s]=er.sum(axis=1)
                    weight=stratum_weights(x,P,tau)[1+s]
                    r=dict(mode=mode,tau_us=tau,start=x,dynamic_support_end=s,weight=weight,n_receiver=args.dynamic,
                        proposals=proposed,accepted_before_truncation=accepted,
                        exact_accept_prob=weight/stratum_weights(x,P,tau)[1:].sum(),
                        invisible_grid_jumps=invisible,max_support_jumps=int(np.isfinite(jumps).sum(1).max()),
                        elapsed_s=time.monotonic()-tt,total_elapsed_s=time.monotonic()-t0)
                    stats.append(r)
                    print(json.dumps(r),flush=True)
            res=assemble_kernel(ac,n_atom,counts,args.dynamic,channels,active,P,tau,COMPONENTS)
            file=HERE/f'{mode}_tau{int(tau)}.npz'
            np.savez_compressed(file,**res,atom_counts=ac,atom_trials=n_atom,dynamic_counts=counts,
                        dynamic_trials=args.dynamic,channels=channels,tau_us=tau,p=P,
                        block_bank=BANK if mode=='fixed' else np.empty((0,592),np.uint8),
                        block_labels=LABELS if mode=='fixed' else np.array(['iid_random']),
                        role=np.array(mode),components=COMPONENTS)
            (fw if mode=='fixed' else iw).append(res)
            print('WROTE',file.name,res['F'].shape,'max(F-P)',np.max(res['F']-res['P']),flush=True)
    agg={}
    for key in ('F','F_lo','F_hi','F_sim_lo','F_sim_hi'):
        agg['fixed_'+key]=np.stack([r[key] for r in fw],axis=1)
        agg['iid_'+key]=np.stack([r[key][0] for r in iw],axis=0)
    np.savez_compressed(HERE/'waveform_kernels.npz',**agg,block_bank=BANK,block_labels=LABELS,
                        fixed_taus=FIXED_TAUS,fixed_channels=FIXED_CH,iid_taus=TAUS,
                        iid_channels=IID_CH,p=P,delta_us=DELTA_US,support_us=SUPPORT_US,components=COMPONENTS)
    with (HERE/'sampling_stats.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    # Flatten numerical matrix checkpoint for reviewer/Step3.
    entries=[]
    for mode,res_list,taus,chans,blocks in (('fixed',fw,FIXED_TAUS,FIXED_CH,LABELS),('iid',iw,TAUS,IID_CH,['iid_random'])):
        for tau,res in zip(taus,res_list):
            for b,block in enumerate(blocks):
                for j,k in enumerate(chans):
                    for x in (0,1):
                        for y in (0,1):
                            entries.append(dict(mode=mode,block=block,tau_us=tau,channel=k,start=x,end=y,
                              P=res['P'][x,y],F=res['F'][b,j,x,y],row95_lo=res['F_lo'][b,j,x,y],row95_hi=res['F_hi'][b,j,x,y],
                              simultaneous95_lo=res['F_sim_lo'][b,j,x,y],simultaneous95_hi=res['F_sim_hi'][b,j,x,y],coupled=bool(active[k])))
    with (HERE/'waveform_kernel_entries.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
    meta=dict(p=P,delta_us=DELTA_US,support_us=SUPPORT_US,tail_us=DELTA_US-SUPPORT_US,master_seed=MASTER,
      fixed_block_seed=BLOCK_SEED,fixed_labels=LABELS.tolist(),fixed_atom_trials=args.fixed_atom,dynamic_trials_per_stratum=args.dynamic,
      iid_atom_source=atom_meta,component_count=COMPONENTS,fixed_shape=list(agg['fixed_F'].shape),iid_shape=list(agg['iid_F'].shape),
      batch=args.batch,elapsed_s=time.monotonic()-t0,original_input_hashes=rx.input_hashes(),
      scope='Discrete sampled actual CTMC conditional synthetic DATA receiver only; CP propagation per row or simultaneous over pre-specified component family; no zero-count smoothing; no policy/reliability/hardware claims.')
    (HERE/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':main()
