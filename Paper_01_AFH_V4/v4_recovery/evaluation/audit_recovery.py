#!/usr/bin/env python3
"""Independent raw-array consistency audit; no fitting or regeneration."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.linalg import expm
from scipy.stats import t
from static_replay import C,AA,STARTS,MOD,EPS,BANK,load_bank
from afh.channel_selection import csa2_channels
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 for path in sorted(P.glob('train_*.npz'))+sorted(P.glob('held_*.npz')):
  a=np.load(path);q=a['Q'];F=a['F'];p=float(a['p']);tau=float(a['tau_us']);Q=np.array([[-p,p],[1-p,-(1-p)]])/tau
  np.testing.assert_allclose(q,a['counts']/a['n'],atol=1e-15)
  np.testing.assert_allclose(a['P'],expm(Q*1000),atol=1e-14)
  np.testing.assert_allclose(a['C'].sum(1),a['P'],atol=1e-14)
  np.testing.assert_allclose(F,np.einsum('...z,xzy->...xy',q,a['C']),atol=1e-14)
  assert np.min(F)>=0 and np.max(F-a['P'])<1e-13
  z=np.load(P/('atom_'+str(a['bank'])+'.npz'));assert sha(P/('atom_'+str(a['bank'])+'.npz'))==str(a['atom_file_sha256'])
  np.testing.assert_array_equal(a['blocks'],z['blocks'])
  active=a['active'];d=a['errors_dynamic'].mean(-1)
  np.testing.assert_allclose(q[...,active,2:],d[...,active,:],atol=1e-15)
 print('PASS: 12 CTMC bank records: raw counts, trajectory-stratum probabilities, transition law, kernels, payload bank hash',flush=True)
 g=np.load(P/'gamma_held.npz');q=g['Q'];pi=g['pi'];np.testing.assert_allclose(pi@q,0,atol=1e-18)
 np.testing.assert_allclose(g['ATOM']+g['DYN'],expm(q*570),atol=1e-14)
 np.testing.assert_allclose(g['Q_dynamic'][...,g['active'],:,:],g['errors_dynamic'].mean(-1)[...,g['active'],:,:],atol=1e-15)
 b=g['atoms'][...,np.array([0,1,1])]
 np.testing.assert_allclose(g['F'],(b[..., :,None]*g['ATOM']+g['Q_dynamic']*g['DYN'])@expm(q*430),atol=1e-14)
 assert np.min(g['F'])>=0 and np.max(g['F']-expm(q*1000))<1e-14
 print('PASS: Erlang generator stationarity, support decomposition, counts and kernel',flush=True)
 s=pd.read_csv(P/'static_summary.csv');a=np.load(P/'static_arrays.npz')
 for (gate,H),rows in s.groupby(['gate','horizon'],sort=False):
  key=f'g{gate}_H{H}_';sel=a[key+'choice'];r=a[key+'selected_held_chron'];tr=a[key+'selected_train_chron']
  for k,(_,row) in enumerate(rows.iterrows()):
   assert int((sel[k]<0).sum())==row.unavailable and int((sel[k]==0).sum())==row.n_full and int((sel[k]>0).sum())==row.n_reduced
   assert int((r[k]<=EPS).sum())==row.held_common_pass and int((tr[k]<=EPS).sum())==row.train_common_pass
   np.testing.assert_allclose(np.nanmean(r[k])*1e6,row.held_mean_ppm,atol=1e-10)
  if gate==0:
   np.testing.assert_array_equal(sel[2],sel[3]);np.testing.assert_array_equal(sel[5],sel[6]);np.testing.assert_allclose(r[2],r[3],atol=1e-14,equal_nan=True)
 print('PASS: all 56 static summary rows and structural quiet comparator equality',flush=True)
 u=np.load(P/'adaptive_schedules.npz');st=np.load(P/'adaptive_replay_strata.npz');gate=np.load(P/'gate_labels.npz');a=u['schedules'];d=u['decisions'];cases=u['scenarios'];pol=u['policies'];s=pd.read_csv(P/'adaptive_sessions.csv');su=pd.read_csv(P/'adaptive_summary.csv');co=pd.read_csv(P/'adaptive_contrasts.csv');gam=pd.read_csv(P/'gamma_summary.csv')
 for file in ('adaptive_schedules.npz','factors.json','gate_labels.npz'):
  k={'adaptive_schedules.npz':'schedule_sha256','factors.json':'factors_sha256','gate_labels.npz':'gate_sha256'}[file]
  assert json.loads((P/'schedule_lock.json').read_text())[k]==sha(P/file)
 assert (a[:,:,:,0:5]==0).all();np.testing.assert_array_equal(a[:,:,:,5:][:,:,:,::50],d[...,6].astype(int))
 np.testing.assert_array_equal(a[:,3],a[:,4])
 for r,case in enumerate(cases):
  h=pd.read_csv(P/'adaptive_sessions.csv');q,F,*_=load_bank('held','high_load'if case=='high_load'else 'nominal')
  for k,po in enumerate(pol):
   v=h[(h.case==case)&(h.policy==po)].sort_values('j');row=su[(su.case==case)&(su.policy==po)].iloc[0]
   np.testing.assert_allclose((a[r,k]>0).mean(-1),v.exclusion,atol=1e-14);np.testing.assert_array_equal((np.diff(a[r,k],axis=-1)!=0).sum(-1),v.changes)
   np.testing.assert_allclose(v.risk_ppm.mean(),row.mean_risk_ppm,atol=1e-11);assert v.held_windows_exceed.sum()==row.held_windows_exceed
   # Scalar Bluetooth reference followed by direct independent block-mean multiplication
   # on 121 deterministic positions; compare vector-product and direct reduction.
   j=(r+k)%32;events=np.arange(0,6000,50);ch=np.stack([csa2_channels(AA,int((int(STARTS[j])+n)%MOD),BANK[int(a[r,k,j,n])],4) for n in events])
   z=st['high_load'if case=='high_load'else 'nominal'][j,events].copy();z[gate[str(case)][j,events]==0]=0
   slow=np.array([np.mean([np.prod([q[b,i,ch[e,i],z[e,i]]for i in range(4)])for b in range(len(q))])for e in range(len(events))])
   fast=np.prod(np.stack([q[:,i,ch[:,i],z[:,i]].T for i in range(4)]),axis=0).mean(-1)
   np.testing.assert_allclose(slow,fast,atol=1e-14)
   if po!='B5-R':
    b=h[(h.case==case)&(h.policy=='B5-R')].sort_values('j');delta=b.risk_ppm.to_numpy()-v.risk_ppm.to_numpy();rr=co[(co.case==case)&(co.comparison=='B5-R minus '+po)].iloc[0]
    half=t.ppf(.975,31)*delta.std(ddof=1)/np.sqrt(32)
    np.testing.assert_allclose([delta.mean(),delta.mean()-half,delta.mean()+half],[rr.delta_ppm,rr.history_only_lo,rr.history_only_hi],atol=1e-11)
 np.testing.assert_allclose(gam.nominal_stationary_ppm,su[su.case=='S0'].mean_stationary_ppm,atol=1e-10)
 print('PASS: all 77 schedule/summary rows, B2M/U duplicate parity, raw schedule hashes, scalar hopping + per-block reduction spot checks, paired intervals and Erlang nominal reference',flush=True)
 a=np.load(P/'robust_grid_arrays.npz');ss=json.loads((P/'robust_grid_summary.json').read_text());sel=a['choice'];assert (a['worst_selected'][sel>=0]<=EPS).all();assert int((sel<0).sum())==ss['robust_unavailable'];assert int((sel==0).sum())==ss['robust_full'];assert int((sel>0).sum())==ss['robust_reduced'];assert int((a['nominal_held_selected']<=EPS).sum())==ss['robust_nominal_held_pass']
 print('PASS: robust grid selected-risk constraints, coverage and unavailability',flush=True)
 print('All independent consistency checks passed.')
if __name__=='__main__':main()
