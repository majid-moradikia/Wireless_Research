#!/usr/bin/env python3
"""All-counter channel-map feasibility and fresh same-map replay in V4 nominal geometry."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
from math import fsum
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
from afh.optimization import BANK,circular_mean,marginal_index
from hops23 import hops
from afh.channel_selection import csa2_channels
EPS=C.EPS; MOD=C.MOD;AA=0x8E89BED6;POL=('B0','B1','B2','B3','B1-K36','B2-K36','B3-K36')
STARTS=np.arange(32)*2048

def validate_selectors(protocol):
 """Keep the seven selection rows distinct from the six curves in panel (a)."""
 if tuple(protocol.get('policies', ())) != POL:
  raise ValueError('Static selector list must match the seven rows returned by select()')
 if protocol.get('static_figure', {}).get('panel_a') != [p for p in POL if p != 'B1-K36']:
  raise ValueError('Unexpected static panel (a) display list')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_bank(bank,case='nominal',phase=0):
 p=HERE/f'{bank}_{case}.npz';z=np.load(p,allow_pickle=False);q=z['Q'][phase];f=z['F'][phase]
 np.testing.assert_allclose(q,z['counts'][phase]/z['n'][phase],atol=1e-15)
 return q,f,float(z['p']),float(z['tau_us'])
def luts(f,p=.1):
 # common uses fixed V3 prior .9,.1, so support stress occupancy separately.
 assert f.ndim==5; pi=np.array([1-p,p]);nb=len(f);m=np.einsum('x,bskxy->bsk',pi,f,optimize=False)
 a=np.einsum('bkx,bjxy->kjby',np.einsum('x,bkxy->bky',pi,f[:,0]),f[:,1],optimize=False)
 b=np.einsum('bkxy,bjy->kjbx',f[:,2],f[:,3].sum(-1),optimize=False)
 ordered=(np.ascontiguousarray(a.reshape(1369,nb*2))@np.ascontiguousarray(b.reshape(1369,nb*2)).T/nb).ravel()
 a=np.einsum('bk,bj->kjb',m[:,0],m[:,1],optimize=False).reshape(1369,nb)
 b=np.einsum('bk,bj->kjb',m[:,2],m[:,3],optimize=False).reshape(1369,nb)
 reset=(np.ascontiguousarray(a)@np.ascontiguousarray(b).T/nb).ravel()
 rng=np.random.default_rng(13155);h=rng.integers(37,size=(1024,4));ix=C.encode(h)
 v=np.broadcast_to(pi,(len(h),nb,2)).copy();r=np.ones((len(h),nb))
 for s in range(4):
  v=np.einsum('hbx,hbxy->hby',v,f[:,s,h[:,s]].transpose(1,0,2,3))
  r*=m[:,s,h[:,s]].T
 np.testing.assert_allclose(ordered[ix],v.sum(-1).mean(-1),atol=3e-15,rtol=2e-13)
 np.testing.assert_allclose(reset[ix],r.mean(-1),atol=3e-15,rtol=2e-13)
 return reset,ordered,m.mean(axis=(0,1))
def plan_nominal():
 plan=hops(AA);rng=np.random.default_rng(192812)
 for m,k in zip(rng.integers(38,size=256),rng.integers(65536,size=256)):
  np.testing.assert_array_equal(plan[m,k],csa2_channels(AA,int(k),BANK[int(m)],4))
 return plan
def means_exact(events,h):
 v=circular_mean(events,h)
 # Reconsider all comparisons near constraint and all near-minimum ties.
 # All sums nonnegative; near guard removes differences due to float addition order.
 d=abs(v-EPS)<=1e-15
 low=v[1:].min(0,keepdims=True)
 t=(v[1:]<=low*(1+1e-12)) & (v[1:]>0)
 t&=t.sum(0,keepdims=True)>1
 d[1:]|=t
 for m,k in zip(*np.where(d)):v[m,k]=fsum(events[m,(k+np.arange(h))%MOD])/h
 return v
def select(ind,cor,b1):
 n=ind.shape[1];k=np.arange(n);r2=ind[1:].argmin(0)+1;r3=cor[1:].argmin(0)+1
 def nat(r,idx):
  return np.where(r[0]<=EPS,0,np.where(r[idx,k]<=EPS,idx,-1))
 return np.stack([np.zeros(n,dtype=int),nat(ind,np.full(n,b1)),nat(ind,r2),nat(cor,r3),np.full(n,b1),r2,r3]).astype(np.int8)
def paired_q_risk(ch,z,q):
 # ch,z have (history,N,4) or (N,4), one payload block reused within event.
 assert ch.shape==z.shape;shape=ch.shape[:-1];h=ch.reshape(-1,4);s=z.reshape(-1,4)
 out=np.ones((len(h),len(q)),float)
 for j in range(4): out*=q[:,j,h[:,j],s[:,j]].T
 return out.mean(-1).reshape(shape)
def stratum_paths(n,h,p,tau,seed):
 xs=[]
 for j in range(n):
  sp=C.intervals(np.random.default_rng(np.random.SeedSequence([seed,j])),p,tau,h*10000)
  a=np.arange(h,dtype=float)[:,None]*10000+np.arange(4)*1000;b=a+570
  st=np.asarray(sp,float).ravel();x=np.searchsorted(st,a,side='right');y=np.searchsorted(st,b,side='right')
  z=np.where(x==y,x%2,2+2*(x%2)+(y%2)).astype(np.uint8);xs.append(z)
 return np.stack(xs)
def static():
 validate_selectors(json.loads((HERE/'protocol.json').read_bytes()))
 t0=time.monotonic();plan=plan_nominal();codes=C.encode(plan)
 tq,tf,p,tau=load_bank('train');hq,hf,_,_=load_bank('held')
 lut={}
 for gate in (0,1):
  if gate:
   a,b,m=luts(tf,p);c,d,_=luts(hf,p)
  else:
   # External disabled, all actual gate samples OFF; q shared across attempts.
   # Any latent CTMC state has same receiver waveform law.
   t=np.broadcast_to(tf,tf.shape).copy();t*=0;T=np.array([[1.,0.],[0.,1.]])
   t=tq[...,0,None,None]*T;u=hq[...,0,None,None]*T
   a,b,m=luts(t,p);c,d,_=luts(u,p)
   np.testing.assert_allclose(a,b,atol=1e-15);np.testing.assert_allclose(c,d,atol=1e-15)
  e=[v[codes] for v in (a,b,c,d)];b1=marginal_index(m);lut[gate]=(e,b1)
 print('exact hops and luts',round(time.monotonic()-t0,1),flush=True)
 summaries=[];data={};remap=None
 for gate in (0,1):
  events,b1=lut[gate]
  for H in (10,50,100,200):
   ti,tc,hi,hc=[means_exact(v,H) for v in events]
   choices=select(ti,tc,b1);k=np.arange(MOD)
   r=np.take_along_axis(hc,np.maximum(choices,0),axis=0);tr=np.take_along_axis(tc,np.maximum(choices,0),axis=0)
   ok=choices>=0;rr=np.where(ok,r,np.nan);tt=np.where(ok,tr,np.nan)
   for i,name in enumerate(POL):
    summaries.append(dict(gate=gate,horizon=H,policy=name,n_starts=MOD,unavailable=int((~ok[i]).sum()),n_full=int((choices[i]==0).sum()),n_reduced=int((choices[i]>0).sum()),train_common_pass=int((ok[i]&(tr[i]<=EPS)).sum()),held_common_pass=int((ok[i]&(r[i]<=EPS)).sum()),held_mean_ppm=float(np.nanmean(rr[i])*1e6),held_median_ppm=float(np.nanmedian(rr[i])*1e6),held_max_ppm=float(np.nanmax(rr[i])*1e6),b1_omit=37-b1))
   data.update({f'g{gate}_H{H}_choice':choices,f'g{gate}_H{H}_selected_train_chron':tt,f'g{gate}_H{H}_selected_held_chron':rr})
   if gate==1 and H==50:
    eligible=np.where((choices[2]==0)&(choices[3]>0)&(tc[0]>EPS))[0]
    n_disagree=int(len(eligible)); print('remap eligible',n_disagree,flush=True)
    if n_disagree:
     # choose largest train chronological advantage in the predeclared class.
     st=int(eligible[np.argmax(tc[0,eligible]-tc[choices[3,eligible],eligible])]);m=int(choices[3,st]);idx=(st+np.arange(H))%MOD
     n=int(idx[np.argmax(events[1][0,idx]-events[1][m,idx])]);remap=dict(start=st,chosen_map=m,omitted_channel=37-m,event=n,hops_full=plan[0,n].tolist(),hops_reduced=plan[m,n].tolist(),train_full_rf_ppm=float(ti[0,st]*1e6),train_full_chron_ppm=float(tc[0,st]*1e6),train_reduced_chron_ppm=float(tc[m,st]*1e6),held_full_chron_ppm=float(hc[0,st]*1e6),held_reduced_chron_ppm=float(hc[m,st]*1e6),event_train_full_ppm=float(events[1][0,n]*1e6),event_train_reduced_ppm=float(events[1][m,n]*1e6),eligible_count=n_disagree,post_selected='Largest training chronological difference among full-map RF-reset selections with full-map chronological risk > epsilon and reduced Markov selection feasible; event selected by largest training event improvement. Illustrative not frequency estimate.')
    else:
     dis=np.where((choices[2]!=choices[3])&(choices[2]>=0)&(choices[3]>=0))[0]
     remap={'eligible_count':0,'other_disagreements':int(len(dis))}
    # Same-map validation over all distinct selections at 32 prespecified starts.
    # Use independent path histories; one fixed 128-path bank common to every pair.
    z=stratum_paths(128,H,p,tau,41052435);rows=[]
    for k0 in STARTS:
     for m in sorted(set(x for x in choices[:,k0] if x>=0)):
      idx=(k0+np.arange(H))%MOD
      ch=np.broadcast_to(plan[m,idx],z.shape)
      risk=paired_q_risk(ch,z,hq).mean(-1)
      rows.append(dict(start=int(k0),map=int(m),n_histories=128,policy_count=int(np.sum(choices[:,k0]==m)),train_rf_ppm=float(ti[m,k0]*1e6),train_chron_ppm=float(tc[m,k0]*1e6),held_stationary_ppm=float(hc[m,k0]*1e6),held_replay_ppm=float(risk.mean()*1e6),held_history_sd_ppm=float(risk.std(ddof=1)*1e6),held_history_se_ppm=float(risk.std(ddof=1)/np.sqrt(128)*1e6)))
    r=pd.DataFrame(rows);r.to_csv(HERE/'static_same_map_replay.csv',index=False)
    mae={k:float(abs(r[k]-r.held_replay_ppm).mean()) for k in ('train_rf_ppm','train_chron_ppm','held_stationary_ppm')}
    (HERE/'static_same_map_mae.json').write_text(json.dumps(dict(n_pairs=len(r),MAE_ppm=mae),indent=2)+'\n')
 pd.DataFrame(summaries).to_csv(HERE/'static_summary.csv',index=False)
 print(pd.DataFrame(summaries).to_string(index=False),flush=True)
 np.savez_compressed(HERE/'static_arrays.npz',**data)
 (HERE/'remap.json').write_text(json.dumps(remap,indent=2)+'\n')
 print('remap',remap,'elapsed',round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':static()
