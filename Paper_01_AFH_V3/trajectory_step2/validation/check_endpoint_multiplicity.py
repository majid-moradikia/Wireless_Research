#!/usr/bin/env python3
"""Endpoint conservation and exploratory familywise comparison, post-hoc.
No reruns or selective counts. Bonferroni across all 72 direct endpoint joints
valid under paired dependence; does not retroactively make marginal rows pass.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import beta
HERE=Path(__file__).resolve().parent
e=pd.read_csv(HERE/'waveform_joint_endpoints_vs_matrix.csv')
r=pd.read_csv(HERE/'waveform_direct_vs_matrix.csv')
assert len(r)==36 and len(e)==72
keys=['tau_us','sequence','law']
n=e.groupby(keys).n_events.agg(['min','max']).reset_index()
assert (n['min']==512).all() and (n['max']==512).all()
s=e.groupby(keys)[['joint_miss_count','direct_joint_risk','matrix_risk','matrix_simultaneous95_lo','matrix_simultaneous95_hi']].sum().reset_index()
m=s.merge(r,on=keys,suffixes=('_jointsum','_risk'))
assert len(m)==36
np.testing.assert_array_equal(m.joint_miss_count,m.misses)
np.testing.assert_allclose(m.direct_joint_risk,m.direct_risk,atol=1e-15,rtol=0)
for c in ['matrix_risk','matrix_simultaneous95_lo','matrix_simultaneous95_hi']:
    np.testing.assert_allclose(m[c+'_jointsum'],m[c+'_risk'],atol=2e-15,rtol=0)
for tau in [250,2000]:
    with np.load(HERE/f'direct_tau{tau}.npz',allow_pickle=False) as z:
        prior=z['prior']; y=z['end']
        for x in (0,1):
            jumps=z[f'forward_x{x}'];idx=z[f'ids_x{x}']
            assert np.all(prior[idx]==x) and np.all(jumps[np.isfinite(jumps)]>=0) and np.all(jumps[np.isfinite(jumps)]<=4000)
            if jumps.shape[1]>1:
                both=np.isfinite(jumps[:,:-1])&np.isfinite(jumps[:,1:])
                assert np.all(jumps[:,1:][both]>jumps[:,:-1][both])
                assert not (np.isinf(jumps[:,:-1])&np.isfinite(jumps[:,1:])).any()
            np.testing.assert_array_equal(y[idx],x^(np.isfinite(jumps).sum(axis=1)%2))
        assert np.unique(z['support_ticks']).size==4*4561 and np.all(z['support_ticks'][1:,0]-z['support_ticks'][:-1,-1]==3440)
        print('tau',tau,'all raw path chronology / endpoint conservation PASS; initial ON',int(prior.sum()),'terminal ON',int(y.sum()))
# Compute exact simultaneous direct 95% family bands by Bonferroni on the
# complete declared all-outcome family of 72 joint comparisons.
a=.05/len(e);k=e.joint_miss_count.to_numpy();N=e.n_events.to_numpy()
e['direct_family95_lo']=np.where(k==0,0.,beta.ppf(a/2,k,N-k+1))
e['direct_family95_hi']=np.where(k==N,1.,beta.ppf(1-a/2,k+1,N-k))
e['family_band_overlaps_calibration95']=(e.direct_family95_lo<=e.matrix_simultaneous95_hi)&(e.matrix_simultaneous95_lo<=e.direct_family95_hi)
e['matrix_point_within_direct_family95']=(e.direct_family95_lo<=e.matrix_risk)&(e.matrix_risk<=e.direct_family95_hi)
e.to_csv(HERE/'endpoint_family_posthoc.csv',index=False,float_format='%.17g')
print('36/36 exact joint count/risk and calibrated interval sum checks pass.')
print('Direct 72 endpoint CP Bonferroni family (post-hoc), calibration overlap:',int(e.family_band_overlaps_calibration95.sum()),'/72; point within family:',int(e.matrix_point_within_direct_family95.sum()),'/72')
print(e[~e.matrix_simultaneous95_overlaps_direct_ci95][keys+['end','joint_miss_count','direct_ci95_lo','direct_ci95_hi','matrix_risk','matrix_simultaneous95_lo','matrix_simultaneous95_hi','direct_family95_lo','direct_family95_hi','family_band_overlaps_calibration95']].to_string(index=False,float_format=lambda f:f'{f:.9g}'))
