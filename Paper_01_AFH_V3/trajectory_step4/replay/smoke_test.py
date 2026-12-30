"""Smoke-test generalized Stage4 code against completed Stage3 data. No synthetic candidate outputs."""
import replay_stability as m
import numpy as np
from pathlib import Path
f=np.load(m.OLDQ,allow_pickle=False)
q=f['Q'][1];b=f['blocks']
a=np.load(m.ARCH3/'schedules.npz',allow_pickle=False)
r=np.load(m.ARCH3/'per_block_session_risk.npz',allow_pickle=False)['risk_ppm']
z=np.load(m.ARCH3/'held_paths_and_strata.npz')['strata']
plan,encoded=m.plan_cached(1,False)
qi=q[0];pairs=m.prep_pair(qi)
# Independent B32 and synthetic concatenated B64 dimension test of old data,
# not used as candidate evaluation bank (test contains old training blocks).
q64=np.concatenate([f['Q'][0,0],qi]);p64=m.prep_pair(q64)
for k in range(3):
    active=a['active'][0,0,k,0]
    hh=plan[active,m.INDICES[0]]
    rr=m.held_session(hh,z[0],(pairs,p64),(qi,q64),check=True)
    np.testing.assert_allclose(rr[0][1]*1e6,r[0,0,0,k],rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose(rr[0][1],rr[1][1][32:],rtol=1e-13,atol=1e-16)
    ec=encoded[a['chosen'][0,0,k,:,:,None],m.COUNTERS]
    assert ec.shape==(32,120,50)
# Prove no reset-vs-ordered forecast discrepancy for old calibration using exact selected map scores.
old=m.read_bank('old','legacy')
lut=m.luts(old['f'][0])[1]
s=m.mean_plan(lut[encoded[a['chosen'][0,0,2,:,:,None],m.COUNTERS]])
np.testing.assert_array_equal(s<=m.EPS,a['passed'][0,0,2].astype(bool))
print('Stage3 reference exact per-block session risk, generalized B64 dimension, B5-R forecast threshold parity: PASS')
