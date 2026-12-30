#!/usr/bin/env python3
"""Independent forward trajectory calibration for recovered nominal geometry and stresses."""
from pathlib import Path
import sys,json,hashlib,os,time,argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/calibration'))
import calibrate_bank as s3
from trajectory_kernel import transition,stratum_weights,conditional_paths,TrajectoryPHY,_white
from calibrate_bank import NK,NS,MASK_SAMPLES,BWIDTH,project,detect
P=json.loads((HERE/'protocol.json').read_text())
MASTER=P['calibration']['master_seed']; NB=32
# The compiled detector reads the module's phase count, not coefficient values.
s3.PHASES=np.array([0,1],int)
PHI=np.deg2rad(P['calibration']['phase_offsets_deg'])
BANKS=('train','held')
ACTIVE=None
def rng(*keys):return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,keys)]))
def write_npz(path,**a):
 tmp=path.with_name('.'+path.name+'.tmp.npz');np.savez_compressed(tmp,**a);os.replace(tmp,path)
def hashp(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def compute_f(q,p,tau):
 C=np.zeros((2,6,2));tail=transition(430,p,tau)
 for x in range(2):
  w=stratum_weights(x,p,tau); C[x,x]=w[0]*tail[x]
  for y in range(2): C[x,2+2*x+y]=w[1+y]*tail[y]
 T=transition(1000,p,tau)
 np.testing.assert_allclose(C.sum(1),T,rtol=1e-13,atol=4e-15)
 f=np.einsum('...z,xzy->...xy',q,C,optimize=False)
 assert (f>=0).all() and np.max(f-T)<1e-14
 return f,C,T
def run(bank,workers):
 bi=BANKS.index(bank);cfg=P['calibration'];na=cfg[f'{bank}_atom'];nd=cfg[f'{bank}_dynamic'];cases=cfg[f'{bank}_cases']
 rx=TrajectoryPHY();active=rx.jscale>0;s3.lib()
 bits=np.stack([rng(1,bi,i).integers(0,2,BWIDTH,dtype=np.uint8) for i in range(NB)])
 s0,sd,truth=rx.prepare_desired(bits);coeff=rx.b[None,:]*np.exp(1j*PHI[:,None]);S=np.ascontiguousarray(rx.a*s0[:,None,None,:]+coeff[None,:,:,None]*sd[:,None,None,:])
 assert S.shape[:3]==(NB,2,NK)
 tasks=[(b,s)for b in range(NB)for s in range(NS)]
 def atom(tup):
  b,s=tup;r=rng(3,bi,b,s,0);sh=(na,MASK_SAMPLES)
  nt,ng=project(_white(r,sh),_white(r,sh),np.ones(sh,bool),rx.h);nt*=rx.nscale
  e0=detect(S[b],nt,ng,np.zeros(NK),truth[b])
  e1=detect(S[b],nt,ng,rx.jscale,truth[b])
  np.testing.assert_array_equal(e0[:,~active],e1[:,~active])
  return np.stack([e0,e1],-2)
 def dyn(tup,p,tau,ci):
  b,s,z=tup;x,y=divmod(z,2);path=conditional_paths(nd,x,y,p,tau,rng(2,bi,b,s,ci,z))
  masks=path.states();assert (masks[:,0]==x).all() and (masks[:,-1]==y).all()
  r=rng(3,bi,b,s,ci,z+1);sh=(nd,MASK_SAMPLES)
  nt,ng=project(_white(r,sh),_white(r,sh),masks,rx.h);nt*=rx.nscale
  err=detect(S[b],nt,ng,rx.jscale,truth[b],active.astype(np.uint8))
  return err,path.jumps
 t0=time.monotonic()
 print('start',bank,'atoms',na,'dynamic',nd,'cases',cases,flush=True)
 with ThreadPoolExecutor(max_workers=workers) as ex:
  af=HERE/f'atom_{bank}.npz'
  if af.exists():
   az=np.load(af);a=az['errors'];np.testing.assert_array_equal(az['blocks'],bits)
  else:
   a=np.empty((2,NB,4,NK,2,na),bool)
   for k,((b,s),e) in enumerate(zip(tasks,ex.map(atom,tasks)),1):
    a[:,b,s]=e
    if k%32==0: print(bank,'atom',k,round(time.monotonic()-t0,1),flush=True)
   write_npz(af,errors=a,blocks=bits,phase_offsets_deg=np.rad2deg(PHI),master=MASTER,n=na)
  for ci,(label,(p,tau)) in enumerate(cases.items(),1):
   fn=HERE/f'{bank}_{label}.npz'
   if fn.exists():continue
   d=np.empty((2,NB,4,NK,4,nd),bool);jp=[];dt=[(b,s,z)for b,s in tasks for z in range(4)]
   for k,((b,s,z),(e,j)) in enumerate(zip(dt,ex.map(lambda t:dyn(t,p,tau,ci),dt)),1):
    d[:,b,s,:,z]=e;jp.append(j)
    if k%128==0:print(bank,label,k,round(time.monotonic()-t0,1),flush=True)
   maxj=max(x.shape[1]for x in jp);j=np.stack([np.pad(x,((0,0),(0,maxj-x.shape[1])),constant_values=np.inf)for x in jp]).reshape(NB,4,4,nd,maxj)
   c=np.concatenate((a.sum(-1),d.sum(-1)),axis=-1);n=np.zeros_like(c);n[...,:2]=na;n[...,2:]=nd
   c[...,~active,:]=np.broadcast_to(c[...,~active,0,None],c[...,~active,:].shape);n[...,~active,:]=na
   q=c/n;f,C,T=compute_f(q,p,tau)
   np.testing.assert_allclose(f[...,~active,:,:],q[...,~active,0,None,None]*T,rtol=1e-13,atol=4e-15)
   write_npz(fn,blocks=bits,counts=c,n=n,Q=q,F=f,C=C,P=T,phase_offsets_deg=np.rad2deg(PHI),p=p,tau_us=tau,active=active,errors_dynamic=d,jumps=j,case_id=ci,bank=bank,master=MASTER,atom_file_sha256=hashp(af))
   print(bank,label,'DONE',fn.name,round(time.monotonic()-t0,1),flush=True)
 print(bank,'COMPLETE',[str(x)for x in cases],round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--banks',nargs='+',choices=BANKS,default=BANKS);args=ap.parse_args()
 for b in args.banks:run(b,args.workers)
