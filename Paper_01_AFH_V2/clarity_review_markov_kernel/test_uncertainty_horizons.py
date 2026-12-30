"""Private nominal H=50 confidence-bound diagnostics. Not a manuscript experiment.
Uses original Radio/bridge generator from GitHub snapshot, fixed seed 2001 per N,
and pinned independent deterministic kernels/CSA2 core from sibling analytic validation.
Each method independently spends total alpha=.05 across three N values (Bonferroni).
No independence across N, channels, or maps is required for simultaneous claims
within one method. Joint claims across methods would require additional alpha splitting.
"""
import sys,csv
from pathlib import Path
import numpy as np
import test_uncertainty_nominal as nominal
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'analytic_kernel_inputs'/'correlation_investigation'))
from investigate_correlation import PI, horizon, matrices, score
H=50
EPS=1e-4
nominal.delta=.05/3
truth=matrices()[2.]
full=tuple(range(37))
drop1=tuple(k for k in full if k!=1)
# Find a clearly labeled outcome-selected diagnostic nearest the exact threshold.
whole=horizon(full,start=0,events=65536)
r=score(truth,whole)
# Sum 50 circular pieces by positive additions, not difference of cumulative sums.
mean_true=np.mean(np.stack([np.roll(r,-ell) for ell in range(H)],axis=0),axis=0)
near=int(np.argmin(np.abs(mean_true-EPS)))
cases=[('full37',57344,full),('omit_1',57344,drop1),('full37_near_boundary_posthoc',near,full)]
print("Posthoc nearest-boundary full-map start",near,"exact ppm",1e6*mean_true[near],flush=True)
rows=[]
for N in [512,2048,8192]:
    F,ci=nominal.build(N,2001)
    for name,start,used in cases:
        hops=horizon(used,start=start,events=H)
        # Validate event from original explanatory example
        if start==57344:
            assert list(hops[57372-start])==([6,29,5,29] if name=='full37' else [6,28,5,28])
        row=dict(N=N,map=name,start=start,horizon=H,alpha_method_per_N=nominal.delta,
                 exact_ppm=score(truth,hops).mean()*1e6,
                 plugin_ppm=score(F,hops).mean()*1e6)
        for method in ['Hoeffding','KL','atom-KL']:
            lo,hi=ci[method]; lower=score(lo,hops).mean()*1e6;upper=score(hi,hops).mean()*1e6
            row[method+'_lower_ppm']=lower;row[method+'_upper_ppm']=upper
            row[method+'_all148_entries_covered']=bool(np.all((lo<=truth+1e-13)&(hi>=truth-1e-13)))
        rows.append(row)
        print(row,flush=True)
with (here/'uncertainty_horizons_output.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
