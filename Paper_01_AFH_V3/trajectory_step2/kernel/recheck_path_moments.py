"""Recompute moment diagnostics with known conditional variance from the
preserved original Monte Carlo means, without redrawing or changing samples.
Full reproduction from scratch: test_paths.py.
"""
import csv,json,math
import numpy as np
from test_paths import HERE,N,moments
old=HERE/'conditional_path_law_tests_studentized.csv'
rows=list(csv.DictReader(old.open()))
previous=json.loads((HERE/'conditional_path_law_summary_studentized.json').read_text())
assert len(rows)==48
moment_index={'first_fraction':0,'first_before_half':1,'jump_count':2,'busy_fraction':3}
cache={}
for r in rows:
    key=int(r['start']),int(r['support_end']),float(r['tau_us'])
    if key not in cache:cache[key]=moments(*key)
    m,v=cache[key];k=moment_index[r['stat']];se=math.sqrt(v[k]/N)
    assert abs(m[k]-float(r['exact']))<1e-12
    a,b=float(r['exponential_mean']),float(r['uniformization_mean'])
    r.update(exact_variance=str(v[k]),exact_se=str(se),
        z_exponential=str((a-m[k])/se),z_uniformization=str((b-m[k])/se),
        z_difference=str((a-b)/(math.sqrt(2)*se)))
    print(key,r['stat'],r['z_exponential'],r['z_uniformization'],r['z_difference'],flush=True)
maxz=max(abs(float(r[k])) for k in ('z_exponential','z_uniformization','z_difference') for r in rows)
with (HERE/'conditional_path_law_tests.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
previous.update(max_abs_z=maxz,passed=bool(maxz<5),
    note='Same original samples; exact conditional variance from semigroup second moments replaces degenerate studentized standard errors that could be zero when no rare >minimum jump count was observed. Prespecified |z|<5 diagnostic is not a formal simultaneous test. Full deterministic regeneration via test_paths.py.')
(HERE/'conditional_path_law_summary.json').write_text(json.dumps(previous,indent=2)+'\n')
print('MAX ABS Z',maxz)
assert maxz<5
