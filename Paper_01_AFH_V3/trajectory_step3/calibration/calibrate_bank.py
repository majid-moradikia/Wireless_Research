"""Stage3 split-replicate shared-block conditional PER bank.

Reuses exact Step1 FIR/GFSK and corrected Step2 conditional CTMC path laws.
No block or residual noise draws reused between split slots or train/held B.
Conditional raw probability estimator, no smoothing. All phase/channel
comparisons share draws within each block/slot/stratum; constant-state atom
draws common over taus. All files here are new Step3 calibration evidence.
"""
from __future__ import annotations
from pathlib import Path
import argparse,ctypes,hashlib,json,os,sys,time,tempfile,subprocess,math
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step2/kernel'))
from trajectory_kernel import (TrajectoryPHY,L,SPS,FS,MASK_SAMPLES,modem,
                    project_noise,conditional_paths,transition,stratum_weights,
                    STATE_TIMES_US,DELTA_US,SUPPORT_US,TAIL_US,_white)
from trajectory_phy import B as BANDWIDTH
MASTER=78802415;BITS_ROLE=1;PATH_ROLE=2;NOISE_ROLE=3
BANKS=np.array(['train','eval']);PHASES=np.array([1,2,3]);TAUS=np.array([250.,2000.,8000.])
RUN_ORDER=[8000,2000,250]
NB=32;NS=4;NA=64;ND=16;NK=37;NZ=6;P=.1
assert PHASES.size==3 and L==560
ZLABELS=np.array(['atom_off','atom_on','dynamic_00','dynamic_01','dynamic_10','dynamic_11'])
BWIDTH=L+2*modem.GUARD
ALL=np.ones(NK,dtype=np.uint8)
_lib=None

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,keys)]))
def make_blocks():
    # Distinct single-block streams and namespaces from every residual draw.
    b=np.stack([np.stack([rng(BITS_ROLE,bank,i).integers(0,2,BWIDTH,dtype=np.uint8)
                         for i in range(NB)]) for bank in range(len(BANKS))])
    assert len({bytes(x) for x in b.reshape(-1,BWIDTH)})==2*NB
    return b

def lib():
    global _lib
    if _lib is None:
        code=HERE/'bank_kernels.c';out=HERE/'bank_kernels.so'
        if not out.exists() or code.stat().st_mtime>out.stat().st_mtime:
            fd,t=tempfile.mkstemp(prefix='bank_kernels_',suffix='.so',dir=HERE);os.close(fd)
            try:
                subprocess.run(['gcc','-O3','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',
                    str(code),'-o',t],check=True);os.replace(t,out)
            finally:
                if os.path.exists(t):os.unlink(t)
        li=ctypes.CDLL(str(out));ptr=np.ctypeslib.ndpointer
        cp=ptr(np.complex128,flags='C_CONTIGUOUS');u8=ptr(np.uint8,flags='C_CONTIGUOUS')
        fp=ptr(np.float64,flags='C_CONTIGUOUS');sz=ctypes.c_size_t
        li.project2.argtypes=[cp,cp,u8,fp,ctypes.c_double,sz,sz,sz,sz,sz,cp,cp]
        li.project2.restype=None
        li.detect_bank.argtypes=[cp,cp,cp,fp,u8,u8,sz,sz,sz,sz,u8];li.detect_bank.restype=None
        _lib=li
    return _lib

def project(zt,ze,mask,h):
    n=len(mask);assert zt.shape==ze.shape==mask.shape==(n,MASK_SAMPLES)
    if not np.all((mask==0)|(mask==1)):raise ValueError('nonbinary gate')
    a=np.empty((n,L+1),np.complex128);b=np.empty_like(a)
    lib().project2(np.ascontiguousarray(zt,np.complex128),np.ascontiguousarray(ze,np.complex128),
        np.ascontiguousarray(mask,np.uint8),np.ascontiguousarray(h[::-1],float),
        np.sqrt(FS/BANDWIDTH),n,MASK_SAMPLES,L+1,SPS,len(h),a,b)
    return a,b

def detect(s,t,z,amp,truth,active=ALL):
    n=len(t);assert s.shape==(len(PHASES),NK,L+1)
    assert t.shape==z.shape==(n,L+1) and len(truth)==L
    a=np.empty((len(PHASES),NK,n),np.uint8)
    lib().detect_bank(np.ascontiguousarray(s,np.complex128),np.ascontiguousarray(t,np.complex128),
        np.ascontiguousarray(z,np.complex128),np.ascontiguousarray(amp,float),
        np.ascontiguousarray(truth,np.uint8),np.ascontiguousarray(active,np.uint8),
        n,len(PHASES),NK,L,a)
    return a.astype(bool)

def phase_coef(rx):
    # Original phase in config plus 1, 2 and 3 quarter-turn increments.
    return np.ascontiguousarray(rx.b[None,:]*np.exp(1j*PHASES[:,None]*np.pi/2))

def desired(rx,b):
    x=np.asarray(b,np.uint8)
    assert x.shape==(2,NB,BWIDTH)
    s0,sd,truth=rx.prepare_desired(x.reshape(-1,BWIDTH))
    bb=phase_coef(rx)
    S=rx.a*s0[:,None,None,:]+bb[None,:,:,None]*sd[:,None,None,:]
    return np.ascontiguousarray(S.reshape(2,NB,len(PHASES),NK,L+1)),truth.reshape(2,NB,L)

def coefficients(tau):
    """M[x,z,y]=Pr(stratum z, next shifted y | current x)."""
    C=np.zeros((2,NZ,2));tail=transition(TAIL_US,P,tau)
    for x in (0,1):
        w=stratum_weights(x,P,tau)
        C[x,x]=w[0]*tail[x]
        for s in (0,1):C[x,2+2*x+s]=w[1+s]*tail[s]
    PP=transition(DELTA_US,P,tau)
    np.testing.assert_allclose(C.sum(1),PP,rtol=2e-14,atol=3e-15)
    return C,PP

def matrix(Q,tau):
    C,PP=coefficients(tau)
    if np.min(Q)<0 or np.max(Q)>1:raise AssertionError('nonprobability Q')
    F=np.einsum('...z,xzy->...xy',Q,C,optimize=False)
    assert np.min(F)>=0 and np.max(F-PP)<5e-15 and np.max(F.sum(-1))<=1+5e-15
    return F,C,PP

def cell_atom(args):
    rx,S,T,bank,i,slot,n=args
    g=rng(NOISE_ROLE,bank,i,slot,0,0)
    sh=(n,MASK_SAMPLES)
    nt,ng=project(_white(g,sh),_white(g,sh),np.ones(sh,bool),rx.h)
    nt*=rx.nscale
    off=detect(S[bank,i],nt,ng,np.zeros(NK),T[bank,i])
    on=detect(S[bank,i],nt,ng,rx.jscale,T[bank,i])
    np.testing.assert_array_equal(off[:,rx.jscale==0,:],on[:,rx.jscale==0,:])
    return np.stack([off,on],axis=2)

def cell_dyn(args):
    rx,S,T,bank,i,slot,tau,z,n=args
    x,s=divmod(z-2,2)
    paths=conditional_paths(n,x,s,P,tau,rng(PATH_ROLE,bank,i,slot,tau,z))
    mask=paths.states()
    assert np.all(mask[:,0]==x) and np.all(mask[:,-1]==s)
    assert np.all(paths.jump_counts>=1)
    g=rng(NOISE_ROLE,bank,i,slot,tau,z)
    sh=(n,MASK_SAMPLES)
    nt,ng=project(_white(g,sh),_white(g,sh),mask,rx.h)
    nt*=rx.nscale
    # No-coupling cells have same conditional law for all z; use exact atom
    # alias later. Do not fabricate dynamic draws/counts for these channels.
    # Active indicator allows detector to skip output computation there.
    err=detect(S[bank,i],nt,ng,rx.jscale,T[bank,i],(rx.jscale>0).astype(np.uint8))
    return err,paths.jumps,paths.proposed,paths.accepted_before_truncation,int(np.sum(np.all(mask[:,1:]==mask[:,:-1],axis=1)))

def run(args):
    t0=time.monotonic();rx=TrajectoryPHY();bits=make_blocks()
    S,T=desired(rx,bits);active=rx.jscale>0
    np.save(HERE/'blocks.npy',bits);np.save(HERE/'phase_coefficients.npy',phase_coef(rx))
    print('BUDGET',dict(B=NB,slots=NS,atoms=NA,dyn=ND,phase=PHASES.tolist(),active=np.flatnonzero(active).tolist()),flush=True)
    # Threading is safe: ctypes releases the GIL; caller owns disjoint arrays
    # and independent stream. Workers affect runtime only, not draws.
    from concurrent.futures import ThreadPoolExecutor
    ex=ThreadPoolExecutor(max_workers=args.workers)
    tasks=[(bank,i,slot) for bank in range(2) for i in range(NB) for slot in range(NS)]
    base_shape=(2,len(PHASES),NB,NS,NK)
    atomfile=HERE/'atom_bank.npz'
    if args.resume and atomfile.exists():
        q=np.load(atomfile,allow_pickle=False)
        ae=q['errors'];assert ae.shape==base_shape+(2,NA)
        assert np.array_equal(q['blocks'],bits) and int(q['master_seed'])==MASTER
    else:
        ae=np.empty(base_shape+(2,NA),bool)
        for j,(idx,err) in enumerate(zip(tasks,ex.map(cell_atom,[(rx,S,T,*idx,NA) for idx in tasks]))):
            bank,i,slot=idx;ae[bank,:,i,slot]=err
            if (j+1)%32==0:print('ATOM cells',j+1,'/',len(tasks),'elapsed',time.monotonic()-t0,flush=True)
        np.savez_compressed(atomfile,errors=ae,blocks=bits,phase_quarters=PHASES,bank_labels=BANKS,
                            atom_trials=NA,master_seed=MASTER,noise_role=NOISE_ROLE)
    atom=ae.sum(-1)
    print('ATOM COMPLETE',ae.shape,'elapsed',time.monotonic()-t0,flush=True)
    written={}
    for tau in RUN_ORDER:
        st=time.monotonic();path=HERE/f'Q_tau{tau}.npz';raw=HERE/f'dynamic_tau{tau}.npz'
        if args.resume and path.exists() and raw.exists():
            q=np.load(path,allow_pickle=False);assert q['Q'].shape==base_shape+(NZ,)
            assert np.array_equal(q['blocks'],bits) and int(q['master_seed'])==MASTER
            written[tau]=q['Q'],q['counts'],q['n'],q['F'];continue
        de=np.empty(base_shape+(4,ND),bool)
        jlists=[];stats=np.empty((2,NB,NS,4,3),np.int64)
        d_tasks=[(*idx,z) for idx in tasks for z in range(2,6)]
        for j,(idx,result) in enumerate(zip(d_tasks,ex.map(cell_dyn,[(rx,S,T,bank,i,slot,tau,z,ND) for bank,i,slot,z in d_tasks]))):
            bank,i,slot,z=idx;err,jumps,proposed,accepted,invisible=result
            de[bank,:,i,slot,:,z-2]=err
            jlists.append(jumps);stats[bank,i,slot,z-2]=proposed,accepted,invisible
            if (j+1)%128==0:print('DYN tau',tau,'cells',j+1,'/',len(d_tasks),'elapsed',time.monotonic()-t0,flush=True)
        jmax=max(a.shape[1] for a in jlists)
        J=np.stack([np.pad(a,((0,0),(0,jmax-a.shape[1])),constant_values=np.inf) for a in jlists]).reshape(2,NB,NS,4,ND,jmax)
        assert np.all(np.isfinite(J).sum(-1)>=1)
        np.savez_compressed(raw,errors_active=de,jumps=J,stats=stats,active=active,
            master_seed=MASTER,tau_us=tau,noise_role=NOISE_ROLE,path_role=PATH_ROLE,
            blocks=bits,phase_quarters=PHASES,bank_labels=BANKS,dynamic_trials=ND,
            dynamic_channels=np.flatnonzero(active),stats_labels=np.array(['proposed','accepted_before_truncation','invisible_grid']))
        counts=np.concatenate([atom,de.sum(-1)],axis=-1)
        n=np.zeros_like(counts);n[...,:2]=NA;n[...,2:]=ND
        # Exact structural zero-coupling receiver law, alias atom OFF.
        counts[...,~active,:]=np.broadcast_to(counts[...,~active,0,None],counts[...,~active,:].shape)
        n[...,~active,:]=NA
        Q=counts/n
        F,C,PP=matrix(Q,tau)
        assert np.all(Q[...,~active,:]==Q[...,~active,0,None])
        np.testing.assert_allclose(F[...,~active,:,:],Q[...,~active,0,None,None]*PP,rtol=2e-14,atol=5e-15)
        # Write exact file once. Readers should wait for atomic rename.
        tmp=HERE/f'.Q_tau{tau}.{os.getpid()}.npz'
        np.savez_compressed(tmp,Q=Q,counts=counts,n=n,F=F,C=C,P=PP,tau_us=tau,
             blocks=bits,phase_quarters=PHASES,phase_radians=rx.config['link']['second_path_phase_rad']+PHASES*np.pi/2,
             bank_labels=BANKS,channels=np.arange(37),z_labels=ZLABELS,master_seed=MASTER,
             active=active,atom_trials=NA,dynamic_trials=ND,slots=np.arange(NS),
             atom_file_sha256=sha(atomfile),dynamic_file_sha256=sha(raw))
        os.replace(tmp,path)
        written[tau]=Q,counts,n,F
        print('WROTE',path.name,Q.shape,'elapsed_tau_s',time.monotonic()-st,'total_s',time.monotonic()-t0,
              'invisible count',int(stats[...,2].sum()),'max jumps',int(np.isfinite(J).sum(-1).max()),flush=True)
    ex.shutdown()
    zz=[written[int(t)] for t in TAUS]
    total={key:np.stack([q[k] for q in zz],axis=1) for k,key in enumerate(['Q','counts','n','F'])}
    np.savez_compressed(HERE/'q_bank.npz',**total,taus_us=TAUS,blocks=bits,
                        phase_quarters=PHASES,bank_labels=BANKS,channels=np.arange(37),
                        z_labels=ZLABELS,slots=np.arange(NS),master_seed=MASTER,active=active,
                        atom_trials=NA,dynamic_trials=ND)
    paths=[atomfile,HERE/'blocks.npy',HERE/'phase_coefficients.npy',HERE/'q_bank.npz',
           *(HERE/f'Q_tau{tau}.npz' for tau in RUN_ORDER),*(HERE/f'dynamic_tau{tau}.npz' for tau in RUN_ORDER)]
    metadata=dict(bank_labels=BANKS.tolist(),blocks_per_bank=NB,slots=NS,atom_trials=NA,dynamic_trials=ND,
      z_labels=ZLABELS.tolist(),phase_quarters=PHASES.tolist(),phase_radians=(rx.config['link']['second_path_phase_rad']+PHASES*np.pi/2).tolist(),
      taus_us=TAUS.tolist(),Q_shape=list(total['Q'].shape),F_shape=list(total['F'].shape),
      master_seed=MASTER,bit_rng_key='[MASTER,1,bank,block]',atom_rng_key='[MASTER,3,bank,block,slot,0,0]',
      path_rng_key='[MASTER,2,bank,block,slot,tau_us,z]',dynamic_noise_rng_key='[MASTER,3,bank,block,slot,tau_us,z]',
      seed_scheme='numpy SeedSequence + default_rng PCG64; separate keys; entire noise block generated with independent real/imag draws; shared phase/channel trials; atom OFF/ON paired; reuse atom over tau only',
      raw_path_stats='dynamic errors_active on uncoupled channels are placeholders, not evaluated, excluded from Q; counts,n there alias off atom exactly',
      p=P,delta_us=DELTA_US,support_us=SUPPORT_US,elapsed_s=time.monotonic()-t0,
      workers=args.workers,zero_coupling_channels=np.flatnonzero(~active).tolist(),
      original_input_hashes=rx.input_hashes(),output_sha256={p.name:sha(p) for p in paths},
      source_sha256={p.name:sha(p) for p in [HERE/'calibrate_bank.py',HERE/'bank_kernels.c']})
    (HERE/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('COMPLETE',json.dumps(metadata,indent=2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--resume',action='store_true')
    run(ap.parse_args())
