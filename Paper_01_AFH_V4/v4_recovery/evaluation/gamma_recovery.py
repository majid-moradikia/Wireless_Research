#!/usr/bin/env python3
"""Erlang(2) busy-dwell stress: genuine 3-state full-trajectory receiver kernel.

Stationary mean on/off dwells match p=.1,tau=2 ms CTMC. Uniformized endpoint
bridges preserve ON1/ON2 phase and whether the binary gate ever changed.
All phase transitions and support timing are included; no scalar PER map.
"""
from pathlib import Path
import json,time,sys,hashlib,os,argparse
import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/calibration'))
import calibrate_bank as s3
from calibrate_bank import TrajectoryPHY,BWIDTH,NS,NK,MASK_SAMPLES,STATE_TIMES_US,project,detect
from trajectory_kernel import _white
MASTER=41876377;p=.1;tau=2000.;S=570.;TAIL=430.;nd=32
Q=np.array([[-p/tau,p/tau,0],[0,-2*(1-p)/tau,2*(1-p)/tau],[2*(1-p)/tau,0,-2*(1-p)/tau]])
PI=np.array([.9,.05,.05]);np.testing.assert_allclose(PI@Q,0.,atol=1e-18)
B=np.eye(3)+Q/max(-Q.diagonal());mu=max(-Q.diagonal())*S
# Augment by flag that records at least one binary activity switch in support.
B6=np.zeros((6,6))
for x in range(3):
 for flag in range(2):
  for y in range(3):B6[2*x+flag,2*y+int(bool(flag or ((x>0)!=(y>0))))]+=B[x,y]
Q6=(B6-np.eye(6))*max(-Q.diagonal());P6=expm(Q6*S)
ATOM=P6[np.arange(0,6,2)[:,None],np.arange(0,6,2)[None,:]]
DYN=P6[np.arange(0,6,2)[:,None],np.arange(1,6,2)[None,:]]
np.testing.assert_allclose(ATOM+DYN,expm(Q*S),atol=1e-15)
assert np.all(DYN>0) and ATOM[0,0]>0
np.testing.assert_allclose(ATOM[0,0],np.exp(-p/tau*S),atol=1e-15)
np.testing.assert_allclose(ATOM[1:,1:],expm(Q[1:,1:]*S),atol=1e-15)
np.testing.assert_allclose(P6.sum(-1),1.,atol=1e-14)
steps=32;pw=np.stack([np.linalg.matrix_power(B6,k)for k in range(steps+1)]);pp=poisson.pmf(np.arange(steps+1),mu)
max_omitted=float(poisson.sf(steps,mu)/DYN.min())
assert max_omitted<1e-30
def rng(*keys):return np.random.default_rng(np.random.SeedSequence([MASTER,*map(int,keys)]))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bridge(x,y,rng):
 """Conditional on endpoint and activity switch; omitted N>32 bounded above."""
 st=2*x;en=2*y+1;w=pp*pw[:,st,en];expected=P6[st,en]
 np.testing.assert_allclose(w.sum(),expected,rtol=5e-13,atol=3e-17)
 N=rng.choice(len(w),size=nd,p=w/w.sum());assert (N>=1).all()
 masks=np.zeros((nd,MASK_SAMPLES),np.uint8);times_out=np.full((nd,steps),np.inf);states_out=np.full((nd,steps),-1,np.int8)
 for n in np.unique(N):
  ix=np.flatnonzero(N==n);cur=np.full(len(ix),st,int);mask=np.full((len(ix),MASK_SAMPLES),x>0,bool)
  times=np.sort(rng.random((len(ix),n))*S,axis=1);flag=np.zeros(len(ix),bool)
  for k in range(n):
   # Bridge conditional next state using transition times remaining to target.
   prob=B6[cur]*pw[n-k-1,:,en][None,:];den=prob.sum(-1)
   assert (den>0).all()
   cdf=np.cumsum(prob/den[:,None],axis=1);cdf[:,-1]=1
   nxt=(rng.random(len(ix))[:,None]>=cdf).sum(-1)
   changed=(nxt//2>0)!=(cur//2>0);flag|=changed
   mask^=changed[:,None]&(STATE_TIMES_US[None,:]>=times[:,k,None])
   cur=nxt;states_out[ix,k]=cur
  assert (cur==en).all() and flag.all()
  assert (mask[:,0]==(x>0)).all() and (mask[:,-1]==(y>0)).all()
  masks[ix]=mask;times_out[ix,:n]=times
 return masks,N,times_out,states_out
def calibrate(workers):
 s3.PHASES=np.array([0]);s3.lib()
 rx=TrajectoryPHY();atom_in=np.load(HERE/'atom_held.npz');bits=atom_in['blocks'];nb=len(bits)
 a=atom_in['errors'][0];na=a.shape[-1];active=rx.jscale>0
 s0,sd,truth=rx.prepare_desired(bits);desired=np.ascontiguousarray(rx.a*s0[:,None,None,:]+rx.b[None,None,:,None]*sd[:,None,None,:])
 def task(tup):
  b,s,x,y=tup;mask,N,times,states=bridge(x,y,rng(1,b,s,x,y));r=rng(2,b,s,x,y)
  sh=(nd,MASK_SAMPLES);nt,ng=project(_white(r,sh),_white(r,sh),mask,rx.h);nt*=rx.nscale
  err=detect(desired[b],nt,ng,rx.jscale,truth[b],active.astype(np.uint8))[0]
  return err,N,times,states
 tasks=[(b,s,x,y)for b in range(nb)for s in range(NS)for x in range(3)for y in range(3)]
 de=np.zeros((nb,NS,NK,3,3,nd),bool);nn=np.zeros((nb,NS,3,3,nd),np.uint8);tt=np.empty((nb,NS,3,3,nd,steps),float);zz=np.empty_like(tt,dtype=np.int8)
 t0=time.monotonic()
 with ThreadPoolExecutor(max_workers=workers) as ex:
  for k,((b,s,x,y),(e,N,t,st)) in enumerate(zip(tasks,ex.map(task,tasks)),1):
   de[b,s,:,x,y]=e;nn[b,s,x,y]=N;tt[b,s,x,y]=t;zz[b,s,x,y]=st
   if k%144==0:print('gamma',k,'/',len(tasks),round(time.monotonic()-t0,1),flush=True)
 qa=a.mean(-1);qd=de.mean(-1);qd[...,~active,:,:]=qa[...,~active,0,None,None]
 qa0=qa[...,np.array([0,1,1])]
 f=(qa0[..., :,None]*ATOM + qd*DYN)@expm(Q*TAIL)
 assert np.min(f)>=0 and np.max(f-expm(Q*1000))<2e-15
 np.testing.assert_allclose(f[...,~active,:,:],qa[...,~active,0,None,None]*expm(Q*1000),atol=1e-15)
 np.savez_compressed(HERE/'gamma_held.npz',F=f,atoms=qa,Q_dynamic=qd,errors_dynamic=de,blocks=bits,active=active,counts_virtual=nn,epoch_times=tt,states_augmented=zz,ATOM=ATOM,DYN=DYN,Q=Q,pi=PI,uniform_mu=mu,max_omitted_conditional=max_omitted,master=MASTER,atom_file_sha256=sha(HERE/'atom_held.npz'))
 print('GAMMA bank complete seconds',round(time.monotonic()-t0,1),'tail upper',max_omitted,flush=True)

def score():
 from static_replay import plan_nominal,load_bank,luts,sha
 sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
 from common import encode
 plan=plan_nominal();a=np.load(HERE/'adaptive_schedules.npz');s=a['schedules'][0];policies=a['policies'];starts=a['counters'];N=s.shape[-1];J=s.shape[1];f=np.load(HERE/'gamma_held.npz')['F']
 # 3-state direct product for scheduled tuples, grouped by unique codes.
 rows=[];event=(starts[:,None]+np.arange(N))%65536
 _,nom,p,tau=load_bank('held');rlut=luts(nom,p)[1]
 for k,pol in enumerate(policies):
  for j in range(J):
   h=plan[s[k,j],event[j]];u,inv=np.unique(encode(h),return_inverse=True)
   hh=np.column_stack([u//37**3,(u//37**2)%37,(u//37)%37,u%37]);np.testing.assert_array_equal(hh[inv],h)
   v=np.broadcast_to(PI,(len(u),len(f),3)).copy()
   for i in range(4):v=np.einsum('hbx,hbxy->hby',v,f[:,i,hh[:,i]].transpose(1,0,2,3),optimize=False)
   g=v.sum(-1).mean(-1)[inv];n=rlut[encode(h)]
   rows.append(dict(policy=str(pol),j=j,gamma_stationary_ppm=float(g.mean()*1e6),nominal_stationary_ppm=float(n.mean()*1e6),exclusion=float((s[k,j]>0).mean()),changes=int((s[k,j,1:]!=s[k,j,:-1]).sum())))
 import pandas as pd
 df=pd.DataFrame(rows);df.to_csv(HERE/'gamma_session.csv',index=False);summary=df.groupby('policy',sort=False).mean(numeric_only=True).reset_index();summary.to_csv(HERE/'gamma_summary.csv',index=False)
 # Match analytical nominal stationary replay exactly.
 a=pd.read_csv(HERE/'adaptive_summary.csv');a=a[a.case=='S0']
 np.testing.assert_allclose(summary.set_index('policy').nominal_stationary_ppm,a.set_index('policy').mean_stationary_ppm,atol=1e-10)
 print(summary.to_string(index=False),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--stage',choices=['calibrate','score','both'],default='both');arg=ap.parse_args()
 if arg.stage!='score':calibrate(arg.workers)
 if arg.stage!='calibrate':score()
