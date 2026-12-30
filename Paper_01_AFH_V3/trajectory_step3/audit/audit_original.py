#!/usr/bin/env python3
"""Independent raw-session reaggregation of original Stage26 history pairing."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[2]
inp=ROOT/'vic_review/stage26'
s=pd.read_csv(inp/'sessions.csv',float_precision='round_trip')
g=pd.read_csv(inp/'paired.csv',float_precision='round_trip')
assert len(s)==3*21*32*3 and not s.duplicated(['tau_us','uid','phase','j','policy']).any()
f=json.loads((inp/'frozen_factors.json').read_text())
assert f['calibration_sha256']==hashlib.sha256((inp/'calibration.csv').read_bytes()).hexdigest()
cal=pd.read_csv(inp/'calibration.csv')
print('Original session count',len(s))
print('Calibration columns',list(cal.columns))
for tau in (250,2000,8000):
    ss=s[s.tau_us==tau]
    assert (ss.n_frames==6000).all() and (ss.n_complete==119).all()
    assert (ss.c0==ss.j*2048).all() and len(ss.uid.unique())==7 and set(ss.phase)=={1,2,3}
    assert ss.groupby('j').external_sha256.nunique().eq(1).all()
    x=ss.pivot(index=['j','uid','phase'],columns='policy',values=['risk_ppm','frac36','changes'])
    for cmp in ('B2-M','B2-A'):
        d=(x.risk_ppm['B5-R']-x.risk_ppm[cmp]).groupby('j').mean()
        mu=d.mean(); se=d.std(ddof=1)/np.sqrt(32); half=t.ppf(.975,31)*se
        ref=g[(g.tau_us==tau)&(g.comparator==cmp)].iloc[0]
        np.testing.assert_allclose([mu,mu-half,mu+half],[ref.delta_ppm,ref.lo_ppm,ref.hi_ppm],atol=1e-10)
        pp=100*(x.frac36['B5-R']-x.frac36[cmp]).mean()
        np.testing.assert_allclose(pp,ref.delta_frac36_pp,atol=1e-10)
        p=2*t.sf(abs(mu)/se,31) if se else np.nan
        np.testing.assert_allclose(p,ref.p_raw,atol=1e-9)
        print(tau,cmp,f'delta={mu:.10g}, ci=[{mu-half:.10g},{mu+half:.10g}], frac-gap pp={pp:.8g}, p={p:.8g}')
print('PASS: raw-session paired means, history t CI and balance reconstruct.')
print('Note: t interval remains a fixed-counter/history-cluster sensitivity, not an exact distribution-free CI.')
