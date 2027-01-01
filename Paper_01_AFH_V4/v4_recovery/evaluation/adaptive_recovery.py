#!/usr/bin/env python3
"""Recovered time-varying nominal link and wrong-assumption sensitivity through V3 waveform banks."""
from pathlib import Path
import sys,json,time
import pandas as pd
import numpy as np
from scipy.stats import t as student_t
from static_replay import *
from afh.controller import regimes
from afh.optimization import BANK,marginal_index
from common import policy
import activation_diagnostics as diagnostics
N=6000;H=50;L=5;W=N//H;J=32
SEED=41052399;E=np.arange(N);TICKS=np.arange(0,N,H);IDX=(STARTS[:,None]+E)%MOD
SCENARIOS=('S0','S1','S2','low_p','high_p','short_tau','long_tau','fade_error','switch_current','switch_delayed','high_load')
POLICIES=('B0','B1-A','B2-A','B2-M','B2-U','B3-Direct','B5-R')
def forecasts(plan):
 codes=C.encode(plan);out={};
 for name,phase in [('nominal',0),('low_p',0),('high_p',0),('short_tau',0),('long_tau',0),('fade_error',1),('high_load',0)]:
  q,f,p,tau=load_bank('train','nominal'if name=='fade_error'else name,phase)
  r,c,m=luts(f,p);quietf=q[...,0,None,None]*np.eye(2)[None,None,None,:,:]
  rq,cq,mq=luts(quietf,p)
  out[name]={'event':np.stack((np.stack((rq[codes],cq[codes])),np.stack((r[codes],c[codes])))), 'b1':np.array([marginal_index(mq),marginal_index(m)])}
  # [gate,model,map,start]
  out[name]['mean']=np.stack([np.stack([means_exact(out[name]['event'][g,m],H) for m in range(2)])for g in range(2)])
  print('forecasts',name,flush=True)
 return out

def calibrate_cost(fo):
 starts=STARTS+1024;ix=(starts[:,None]+TICKS+L)%MOD
 f=fo['nominal']['mean'];i=f[1,0,:,ix].copy();r=f[1,1,:,ix].copy()
 # Numpy advanced indexing produces [J,W,M] (checked below).
 assert i.shape==(J,W,38),i.shape
 grid=np.arange(1,101)/100;cost=policy.operating(i,grid).mean(axis=1);target=policy.operating(r,[1]).mean(axis=1)[0]
 factor=policy.match(grid,cost,target)
 gap=np.round(abs(cost-target),12);u=float(grid[min(range(len(grid)),key=lambda k:(gap[k,1],gap[k,0],-grid[k]))])
 result=dict(factor_match_K=factor,factor_match_updates=u,target_frac36=float(target[0]),target_changes=float(target[1]),training_counters=starts.tolist(),mean_K_frac=float(cost[np.where(grid==factor)[0][0],0]),mean_U_changes=float(cost[np.where(grid==u)[0][0],1]))
 pd.DataFrame(dict(factor=grid,exclusion=cost[:,0],changes=cost[:,1])).to_csv(HERE/'factor_grid.csv',index=False)
 (HERE/'factors.json').write_text(json.dumps(result,indent=2)+'\n')
 print('factors',result,flush=True)
 return factor,u

def gates():
 base=(regimes(N)&1).astype(np.uint8);out={}
 for k in range(3):out[f'S{k}']=np.broadcast_to(base[k],(J,N)).copy()
 s,shift=diagnostics.switching_gates(base[2],J,SEED)
 # The observation delay affects what the controller sees, never the actual gate.
 for x in ('low_p','high_p','short_tau','long_tau','fade_error','high_load'):out[x]=out['S0'].copy()
 out['switch_current']=s;out['switch_delayed']=s.copy();out['switch_delayed_obs']=s[:,np.maximum(E-50,0)]
 np.savez_compressed(HERE/'gate_labels.npz',**out,phase_advance=shift)
 return out

def decide(fo,g,case,pol,j,mfac,ufac):
 """Each map assessment sees only gate at current/stale time; not actual latent path."""
 assumed=case if case in fo else 'nominal';ob=g['switch_delayed_obs'][j] if case=='switch_delayed' else g[case][j]
 model=int(pol in ('B0','B3-Direct','B5-R'));fac=mfac if pol=='B2-M' else ufac if pol=='B2-U' else 1.
 threshold=EPS*fac;mat=fo[assumed]['mean'];act=0;streak=0;prev_pending=False
 chosen=[];rows=[];changes=guards=fallbacks=qualdelay=0;wait_start=None;delays=[]
 for n in TICKS:
  gg=int(ob[n]);counter=int((STARTS[j]+n+L)%MOD);r=mat[gg,model,:,counter]
  if pol=='B0':raw=0
  else:
   allow=np.arange(38) if pol!='B1-A' else np.array(sorted(set((0,int(fo[assumed]['b1'][gg]),act))))
   feasible=allow[r[allow]<=threshold]
   if len(feasible):
    raw=0 if 0 in feasible else int(feasible[np.argmin(r[feasible])])
   else:raw=int(allow[np.argmin(r[allow])])
  qual=bool(act and raw==0 and r[act]<=threshold and r[0]<=.8*threshold)
  guard=bool(pol not in ('B3-Direct','B0') and act and raw==0 and r[act]<=threshold)
  hold=guard and not(qual and streak)
  m=act if hold else raw
  fallback=bool(pol!='B0' and r[m]>threshold)
  if wait_start is None and qual:wait_start=int(n)
  if m==0 and act>0:
   if wait_start is not None:delays.append(int(n+L-wait_start))
   wait_start=None
  elif not qual:wait_start=None
  elif m!=act:wait_start=None
  rows.append((int(n),int(n+L),int(counter),int(gg),int(act),int(raw),int(m),bool(hold),bool(qual),fallback,float(r[m]),float(r[0])))
  changes+=int(m!=act);guards+=int(hold);fallbacks+=int(fallback);streak=int(qual and hold);act=m;chosen.append(m)
 active=np.r_[np.zeros(L,np.uint8),np.asarray(chosen,dtype=np.uint8)[np.arange(N-L)//H]]
 assert int((active[1:]!=active[:-1]).sum())==changes
 return active,np.asarray(rows,dtype=float),dict(changes=changes,guard_holds=guards,fallbacks=fallbacks,exclusion=float((active>0).mean()),restore_delays=delays,censored=int(active[-1]>0))

def fresh_strata(p,tau):
 st=[]
 for j in range(J):
  span=C.intervals(C.session_rng(j,'external',SEED),p,tau,N*10000)
  z,_,_,_=C.strata(span);st.append(z)
 return np.stack(st)

def statify():
 t0=time.monotonic();plan=plan_nominal();fo=forecasts(plan);mfac,ufac=calibrate_cost(fo);g=gates()
 schedules=np.empty((len(SCENARIOS),len(POLICIES),J,N),np.uint8);decision=np.empty((len(SCENARIOS),len(POLICIES),J,W,12),float);meta={}
 for r,case in enumerate(SCENARIOS):
  # Primary S0/S1/S2 uses all restored policies; sensitivity restrict B2-M and B5-R plus B0/B2-A for context.
  for k,pol in enumerate(POLICIES):
   for j in range(J):
    a,d,m=decide(fo,g,case,pol,j,mfac,ufac);schedules[r,k,j]=a;decision[r,k,j]=d;meta[r,k,j]=m
 # Freeze maps before drawing held histories. Each frozen active schedule depends solely on exogenous regime labels and assumed bank.
 np.savez_compressed(HERE/'adaptive_schedules.npz',schedules=schedules,decisions=decision,scenarios=np.array(SCENARIOS),policies=np.array(POLICIES),counters=STARTS,decision_columns=np.array(['nd','na','ca','obs_gate','active_assess','raw_map','chosen_map','guard_hold','qualifies','fallback','own_forecast','full_forecast']))
 (HERE/'schedule_lock.json').write_text(json.dumps(dict(schedule_sha256=sha(HERE/'adaptive_schedules.npz'),factors_sha256=sha(HERE/'factors.json'),gate_sha256=sha(HERE/'gate_labels.npz'),no_held_traffic_or_receiver_outcomes=True),indent=2)+'\n')
 print('schedules frozen',round(time.monotonic()-t0,1),flush=True)
 # Audit nominal B2-A and B5-R decisions with the independently archived vector implementation (same model/clock, phase0).
 ix=(STARTS[:,None]+TICKS+L)%MOD
 for k,pol,mode,fac in [(2,'B2-A',0,1),(3,'B2-M',0,mfac),(4,'B2-U',0,ufac),(6,'B5-R',1,1)]:
  arr=fo['nominal']['mean'][1,mode,:,ix]
  ref=policy.expand(policy.schedule(arr,[fac])['chosen'][0]);np.testing.assert_array_equal(schedules[0,k],ref)
 # Independent old chronological controller checks B1-A/B3-Direct and switched B5-R at threshold1.
 from afh.controller import replay
 for case in ('S0','S2','switch_current'):
  r=SCENARIOS.index(case)
  for pol,mode in [('B1-A',0),('B3-Direct',1),('B5-R',1)]:
   def lookup(label,counter):
    s=fo['nominal']['mean'][label,mode,:,counter]
    return np.stack([s,np.zeros_like(s),np.zeros_like(s)],-1),int(fo['nominal']['b1'][label])
   for j in (0,11,31):
    # numeric gate code 0-1 is legitimate archived scenario label; map algorithm independent.
    ref,_=replay(pol,g[case][j],int(STARTS[j]),lookup)
    np.testing.assert_array_equal(schedules[r,POLICIES.index(pol),j],ref)
 print('schedule replay parity passed',flush=True)
 hs={};actual={};eval_lut={}
 for name in ('nominal','high_load'):
  q,f,p,tau=load_bank('held',name);actual[name]=(q,p,tau);hs[name]=fresh_strata(p,tau)
  z=np.where(g['S0'][...,None]>0,hs[name],0);assert z.shape==(J,N,4)
  _,c,_=luts(f,p);c0=luts(q[...,0,None,None]*np.eye(2),p)[1];codes=C.encode(plan);eval_lut[name]=np.stack([c0[codes],c[codes]])
 np.savez_compressed(HERE/'adaptive_replay_strata.npz',**hs)
 rows=[];window_counts=[]
 for r,case in enumerate(SCENARIOS):
  name='high_load'if case=='high_load'else 'nominal';q,p,tau=actual[name];gate=g[case]
  st=np.where(gate[...,None]>0,hs[name],0)
  # Keep the original half-open diagnostic for comparison. The inclusive
  # flag counts switches through the actual activation at event n+L.
  before,through=diagnostics.lag_flags(gate,TICKS,L)
  for j in range(J):
   for k,pol in enumerate(POLICIES):
    a=schedules[r,k,j];ch=plan[a,IDX[j]];risk=paired_q_risk(ch,st[j],q)
    stat=eval_lut[name][gate[j],a,IDX[j]]
    m=meta[r,k,j].copy();restores=m.pop('restore_delays')
    # Complete assessment windows after lag, hold fixed active map during each.
    rwin=risk[L:L+119*H].reshape(119,H).mean(-1)
    swin=stat[L:L+119*H].reshape(119,H).mean(-1)
    d=decision[r,k,j,:119];assert (a[L:L+119*H].reshape(119,H)==d[:,6,None]).all()
    win_g=gate[j,L:L+119*H].reshape(119,H)
    # Forecast/realized gate classification at *common chronological model*, not internal policy forecast.
    assumed=case if case in fo else 'nominal';cf=fo[assumed]['mean'][d[:,3].astype(int),1,d[:,6].astype(int),d[:,2].astype(int)]
    if case in ('S0','S1','S2','switch_current','switch_delayed'):
     true_train=fo['nominal']['event'][gate[j],1,a,IDX[j]][L:L+119*H].reshape(119,H).mean(-1)
     toggled=int(((cf<=EPS)!=(true_train<=EPS)).sum())
    else:toggled=-1
    rows.append(dict(case=case,policy=pol,j=j,risk_ppm=float(risk.mean()*1e6),stationary_ppm=float(stat.mean()*1e6),held_windows_exceed=int((rwin>EPS).sum()),stationary_windows_exceed=int((swin>EPS).sum()),complete=119,gate_changes_in_window=int((win_g.min(-1)!=win_g.max(-1)).sum()),lag_gate_change=int(before[j].sum()),classification_toggles=toggled,n_completed_restores=len(restores),restore_delay_median_events=float(np.median(restores))if restores else np.nan,restore_delay_sum_events=int(sum(restores)),restore_delays=';'.join(map(str,restores)),actual_external_enabled=float(gate[j].mean()),**m))
    rows[-1]["lag_gate_change_through_activation"]=int(through[j].sum())
   if j==0:
    # Audit direct per-slot held conditional risk against alternative pair contraction.
    ch=plan[schedules[r,0,j],IDX[j]];pair=C.importlib if False else None
    ii=np.arange(0,N,19);pr=np.ones((len(ii),len(q)))
    for s in range(4):pr*=q[:,s,ch[ii,s],st[j,ii,s]].T
    np.testing.assert_allclose(pr.mean(-1),paired_q_risk(ch[ii],st[j,ii],q),atol=1e-15)
  print('replayed',case,round(time.monotonic()-t0,1),flush=True)
 df=pd.DataFrame(rows);df.to_csv(HERE/'adaptive_sessions.csv',index=False)
 summary=[];delta=[]
 for case in SCENARIOS:
  sub=df[df.case==case];base=sub[sub.policy=='B5-R'].sort_values('j')
  for pol in POLICIES:
   a=sub[sub.policy==pol].sort_values('j');mean=a.risk_ppm.mean();x=base.risk_ppm.to_numpy()-a.risk_ppm.to_numpy();se=x.std(ddof=1)/np.sqrt(J);half=float(student_t.ppf(.975,J-1)*se)
   delays=[int(z)for ds in a.restore_delays.fillna('') for z in ds.split(';') if z]
   summary.append(dict(case=case,policy=pol,n_histories=len(a),mean_risk_ppm=float(mean),mean_stationary_ppm=float(a.stationary_ppm.mean()),mean_exclusion=float(a.exclusion.mean()),mean_changes=float(a.changes.mean()),guard_holds_total=int(a.guard_holds.sum()),fallbacks_total=int(a.fallbacks.sum()),held_windows_exceed=int(a.held_windows_exceed.sum()),n_complete=int(a.complete.sum()),completed_restores=len(delays),median_completed_restore_delay_ms=float(np.median(delays)*10)if delays else np.nan,censored=int(a.censored.sum()),gate_windows_total=int(a.gate_changes_in_window.sum()),lag_gate_total=int(a.lag_gate_change.sum()),classification_toggles=int(a.classification_toggles.sum())if a.classification_toggles.min()>=0 else np.nan))
   # The legacy restoration count includes only returns with a measured
   # qualifying delay. All physical returns can be counted on active maps.
   active=schedules[SCENARIOS.index(case),POLICIES.index(pol)]
   summary[-1].update(
       lag_gate_total_through_activation=int(a.lag_gate_change_through_activation.sum()),
       completed_qualifying_restores=len(delays),
       all_returns_to_full=int(((active[:,:-1]>0)&(active[:,1:]==0)).sum()),
       sessions_ending_reduced=int(a.censored.sum()))
   if pol!='B5-R':delta.append(dict(case=case,comparison=f'B5-R minus {pol}',delta_ppm=float(x.mean()),history_only_lo=float(x.mean()-half),history_only_hi=float(x.mean()+half),exclusion_gap_pp=float(100*(base.exclusion.mean()-a.exclusion.mean())),change_gap_per_min=float(base.changes.mean()-a.changes.mean())))
 pd.DataFrame(summary).to_csv(HERE/'adaptive_summary.csv',index=False);pd.DataFrame(delta).to_csv(HERE/'adaptive_contrasts.csv',index=False)
 # Keep rerun outputs separate from the published 32-pair supplement.
 paired_dir=HERE/'runs'/f'activation_v1_{time.time_ns()}'
 diagnostics.export(HERE/'adaptive_summary.csv',paired_dir,HERE/'adaptive_sessions.csv')
 print('Activation and paired observation-delay results',paired_dir,flush=True)
 print(pd.DataFrame(summary).to_string(index=False),flush=True)
 print('COMPLETE',round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':statify()
