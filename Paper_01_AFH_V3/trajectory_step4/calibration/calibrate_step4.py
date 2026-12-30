"""Step4 primary-persistence, independently seeded, nested-resolution waveform banks.

Frozen Step3 receiver, exact sampled continuous CTMC exposure, shared guarded
payload block across four conditionally independent noise/path slot replicas.
Only synthetic DATA; no ACK or whitening claims. See contract.json.
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,os,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/calibration'))
import calibrate_bank as s3
from calibrate_bank import (TrajectoryPHY,modem,conditional_paths,_white,STATE_TIMES_US,
  MASK_SAMPLES, L, NK, NS, P, PHASES, ZLABELS, BWIDTH, project, detect, matrix)
MASTER=98261234;TAU=8000;NA=256;ND=64;LA=64;LD=16
BANKS={'eval':(0,64),'train1':(1,32),'train2':(2,32),'train3':(3,32)}
ACTIVE=None

def rng(*keys):return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,keys)]))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic_npz(path,**kwargs):
    tmp=path.with_name(f'.{path.stem}.{os.getpid()}.npz')
    np.savez_compressed(tmp,**kwargs);os.replace(tmp,path)
def atomic_json(path,d):
    tmp=path.with_name(f'.{path.stem}.{os.getpid()}.json')
    tmp.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(tmp,path)

def make_blocks(bid,nb):
    return np.stack([rng(1,bid,i).integers(0,2,BWIDTH,dtype=np.uint8) for i in range(nb)])
def desired(rx,b):
    s0,sd,truth=rx.prepare_desired(b)
    bb=s3.phase_coef(rx)
    S=rx.a*s0[:,None,None,:]+bb[None,:,:,None]*sd[:,None,None,:]
    return np.ascontiguousarray(S),truth

def atom_task(args):
    rx,S,T,bid,i,s=args
    g=rng(3,bid,i,s,0,0)
    sh=(NA,MASK_SAMPLES)
    nt,ng=project(_white(g,sh),_white(g,sh),np.ones(sh,bool),rx.h);nt*=rx.nscale
    off=detect(S[i],nt,ng,np.zeros(NK),T[i])
    on=detect(S[i],nt,ng,rx.jscale,T[i])
    np.testing.assert_array_equal(off[:,rx.jscale==0,:],on[:,rx.jscale==0,:])
    return np.stack([off,on],axis=2)

def dyn_task(args):
    rx,S,T,bid,i,s,z=args
    x,y=divmod(z-2,2)
    paths=conditional_paths(ND,x,y,P,TAU,rng(2,bid,i,s,TAU,z))
    mask=paths.states();assert np.all(mask[:,0]==x) and np.all(mask[:,-1]==y) and np.all(paths.jump_counts>=1)
    g=rng(3,bid,i,s,TAU,z);sh=(ND,MASK_SAMPLES)
    nt,ng=project(_white(g,sh),_white(g,sh),mask,rx.h);nt*=rx.nscale
    err=detect(S[i],nt,ng,rx.jscale,T[i],(rx.jscale>0).astype(np.uint8))
    return err,paths.jumps,paths.proposed,paths.accepted_before_truncation,int(np.sum(np.all(mask[:,1:]==mask[:,:-1],axis=1)))

def counts_and_n(ae,de,active,na,nd):
    c=np.concatenate([ae[...,:na].sum(-1),de[...,:nd].sum(-1)],axis=-1)
    n=np.empty_like(c);n[...,:2]=na;n[...,2:]=nd
    c[...,~active,:]=np.broadcast_to(c[...,~active,0,None],c[...,~active,:].shape)
    n[...,~active,:]=na
    assert (c>=0).all() and (c<=n).all()
    return c,n

def run_bank(label,workers):
    start=time.monotonic();bid,nb=BANKS[label];rx=TrajectoryPHY();bits=make_blocks(bid,nb)
    assert len(set(map(bytes,bits)))==nb
    S,T=desired(rx,bits);active=rx.jscale>0
    shape=(len(PHASES),nb,NS,NK)
    atomfile=HERE/f'atom_{label}.npz';dynfile=HERE/f'dynamic_{label}_tau{TAU}.npz';qfile=HERE/f'Q_{label}_tau{TAU}.npz'
    if qfile.exists():raise RuntimeError(f'Bank already exists: {qfile}; no implicit overwrite')
    print('BANK',label,nb,NA,ND,'START',flush=True)
    ae=np.empty(shape+(2,NA),bool);de=np.empty(shape+(4,ND),bool)
    tasks=[(i,s) for i in range(nb) for s in range(NS)]
    # Interleaves no banks; every published chunk is independently reproducible.
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for j,(idx,err) in enumerate(zip(tasks,ex.map(atom_task,[(rx,S,T,bid,*idx) for idx in tasks]))):
            i,s=idx;ae[:,i,s]=err
            if (j+1)%32==0:print(label,'ATOM',j+1,'/',len(tasks),round(time.monotonic()-start,2),flush=True)
        atomic_npz(atomfile,errors=ae,blocks=bits,bank_id=bid,bank_label=label,master_seed=MASTER,atom_trials=NA,phase_quarters=PHASES)
        d_tasks=[(*idx,z) for idx in tasks for z in range(2,6)]
        jl=[];stats=np.empty((nb,NS,4,3),np.int64)
        for j,(idx,result) in enumerate(zip(d_tasks,ex.map(dyn_task,[(rx,S,T,bid,*idx) for idx in d_tasks]))):
            i,s,z=idx;err,jumps,proposed,accepted,invisible=result
            de[:,i,s,:,z-2]=err;jl.append(jumps);stats[i,s,z-2]=(proposed,accepted,invisible)
            if (j+1)%128==0:print(label,'DYN',j+1,'/',len(d_tasks),round(time.monotonic()-start,2),flush=True)
    jmax=max(a.shape[1] for a in jl)
    J=np.stack([np.pad(a,((0,0),(0,jmax-a.shape[1])),constant_values=np.inf) for a in jl]).reshape(nb,NS,4,ND,jmax)
    assert np.all(np.isfinite(J).sum(-1)>=1)
    atomic_npz(dynfile,errors_active=de,jumps=J,stats=stats,active=active,blocks=bits,bank_id=bid,bank_label=label,master_seed=MASTER,dynamic_trials=ND,tau_us=TAU,phase_quarters=PHASES,dynamic_channels=np.flatnonzero(active),stats_labels=np.array(['proposed','accepted_before_truncation','invisible_grid']))
    hi,hn=counts_and_n(ae,de,active,NA,ND);lo,ln=counts_and_n(ae,de,active,LA,LD)
    assert (hi>=lo).all() and (hi-lo<=hn-ln).all()
    hq=hi/hn;lq=lo/ln
    fh,C,PP=matrix(hq,TAU);fl,Cl,PPl=matrix(lq,TAU)
    np.testing.assert_array_equal(C,Cl);np.testing.assert_array_equal(PP,PPl)
    for q,f in ((hq,fh),(lq,fl)):
        np.testing.assert_array_equal(q[...,~active,:],np.broadcast_to(q[...,~active,0,None],q[...,~active,:].shape))
        np.testing.assert_allclose(f[...,~active,:,:],q[...,~active,0,None,None]*PP,rtol=2e-14,atol=5e-15)
    # Raw hashes saved in same published record; matrices available only after all checks.
    atomic_npz(qfile,Q_high=hq,Q_low=lq,F_high=fh,F_low=fl,counts_high=hi,counts_low=lo,n_high=hn,n_low=ln,C=C,P=PP,
        blocks=bits,bank_id=bid,bank_label=label,master_seed=MASTER,tau_us=TAU,phase_quarters=PHASES,
        phase_radians=rx.config['link']['second_path_phase_rad']+PHASES*np.pi/2,channels=np.arange(NK),slots=np.arange(NS),z_labels=ZLABELS,active=active,
        atom_trials_high=NA,dynamic_trials_high=ND,atom_trials_low=LA,dynamic_trials_low=LD,atom_file_sha256=sha(atomfile),dynamic_file_sha256=sha(dynfile))
    meta={'bank_label':label,'bank_id':bid,'master_seed':MASTER,'blocks':nb,'tau_us':TAU,'channels':NK,'phase_quarters':PHASES.tolist(),'slots':NS,'atom_high':NA,'atom_low':LA,'dynamic_high':ND,'dynamic_low':LD,'nested_first_trials':True,
          'seed_roles':{'bits':'[MASTER,1,bank_id,block]','atoms':'[MASTER,3,bank_id,block,slot,0,0]','path':'[MASTER,2,bank_id,block,slot,tau,z]','noise_dynamic':'[MASTER,3,bank_id,block,slot,tau,z]'},'Q_shape':list(hq.shape),'F_shape':list(fh.shape),
          'origin':'frozen Stage3 project/detect/conditional path helpers; no receiver/source modifications', 'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (HERE/'calibrate_step4.py',ROOT/'trajectory_step3/calibration/calibrate_bank.py',ROOT/'trajectory_step3/calibration/bank_kernels.c')},'input_hashes':rx.input_hashes(),
          'file_hashes':{p.name:sha(p) for p in (atomfile,dynfile,qfile)},'elapsed_s':time.monotonic()-start,'workers':workers,'invisible_dynamic_paths':int(stats[...,2].sum()),'max_actual_jumps':int(np.isfinite(J).sum(-1).max()),'no_coupling_channels':np.flatnonzero(~active).tolist()}
    atomic_json(HERE/f'metadata_{label}.json',meta)
    print('PUBLISHED',str(qfile),meta['elapsed_s'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--banks',nargs='+',choices=BANKS,default=list(BANKS));args=ap.parse_args()
    # Frozen C helper compiled serially if necessary, then threads use it.
    s3.lib()
    for label in args.banks:run_bank(label,args.workers)
