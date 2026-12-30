#!/usr/bin/env python3
"""Read archived CSV extracts and verify original VI-A claims; no simulation."""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
os.chdir(Path(__file__).resolve().parent)
ppm=1e6
primary=pd.read_csv('example_primary.csv')
assert len(primary)==147 and not primary.duplicated(['c0','map_id']).any()
assert list(sorted(primary.c0.unique()))==list(range(0,65536,2048))
assert (primary.n_episodes==128).all()
print('Primary held verdicts:',primary.held_verdict.value_counts().to_dict())
mae=[np.abs(primary[c]-primary.held_risk).mean()*ppm for c in ['independent_risk','Markov_risk']]
print('Original IID / Markov MAE (ppm):',mae,'reduction %:',100*(1-mae[1]/mae[0]))
window=pd.read_csv('example_window.csv')
held=pd.read_csv('example_held.csv')
for i,bank in enumerate([0,36]):
 a=window[window.bank_row==bank]
 assert tuple(a.counter)==tuple(range(57344,57394))
 assert np.allclose(a[['independent_ppm','markov_ppm']].mean().to_numpy(),held[['independent_risk','Markov_risk']].iloc[i].to_numpy()*ppm)
 print('Worked example row',bank,':',a[a.counter==57372].to_dict('records')[0])
 print('Original full-window estimate / held risk [CI] ppm:',held[['independent_risk','Markov_risk','held_risk','held_risk_low','held_risk_high']].iloc[i].to_numpy()*ppm)
radio=pd.read_csv('23_radio_nominal.csv')
assert len(radio)==37
print('Channel marginal DATA PERs:',radio.query('channel in [1,5,6,28,29]')[['channel','marginal_qd']].to_dict('records'))
pairs=pd.read_csv('20C_held_paired_combined.csv')
pairs=pairs[pairs.comparison=='B2-B3']
for group,n in [('primary',32),('diagnostic',24)]:
 for scope in ['natural','fixed36']:
  a=pairs[(pairs.group==group)&(pairs.scope==scope)]
  assert len(a)==n and (a.n_episodes==(128 if group=='primary' else 512)).all()
  width=t.ppf(.975,a.n_episodes-1)*a.delta_risk_sd/np.sqrt(a.n_episodes)
  assert np.allclose(a.delta_risk_low,a.delta_risk-width,atol=1e-15)
  assert np.allclose(a.delta_risk_high,a.delta_risk+width,atol=1e-15)
  print(group,scope,': same maps',a.same_map.sum(),'positive deltas',sum(a.delta_risk>0),'CI entirely positive',sum(a.delta_risk_low>0),'mean B2−B3 ppm',a.delta_risk.mean()*ppm)
targets=pd.read_csv('20C_diagnostic_targets.csv')
counts=pd.read_csv('20C_diagnostic_counts.csv')
assert len(targets)==24 and targets.c0.nunique()==24 and (targets.status=='SELECTED').all()
assert counts.n_candidates.sum()==2818
assert targets.groupby('stratum').size().eq(8).all()
print('Diagnostic counts:',counts[['stratum','n_candidates','selected']].to_dict('records'))
verdicts=pd.read_csv('20C_held_counts_combined.csv')
for group in ['primary','diagnostic']:
 a=verdicts.query('group==@group and scope=="natural" and model=="Markov"')
 print(group,'verdict totals:',a.groupby('policy')[['n_pass','n_fail','n_ambiguous','n_unavailable']].sum().to_dict('index'))
print('Coverage original:',pd.read_csv('static_01.csv').to_string(index=False))
