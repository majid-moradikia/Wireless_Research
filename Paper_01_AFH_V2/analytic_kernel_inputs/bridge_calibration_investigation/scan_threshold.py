"""Fixed nominal DATA model: scan 65536 full-map starts; no controller rerun."""
from pathlib import Path
import sys
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'correlation_investigation'))
from investigate_correlation import AA, csa2_channels, matrices, score, horizon
THRESHOLD=100.0
used=tuple(range(37))
hops=np.array([csa2_channels(AA,i,used) for i in range(65536)])
def hscore(F):
    r=score(F,hops)*1e6
    cs=np.r_[0,np.cumsum(np.r_[r,r[:49]])]
    return (cs[50:]-cs[:-50])/50
def main():
    exact=matrices()[2.]
    truth=hscore(exact)
    closest=int(np.argmin(abs(truth-THRESHOLD)))
    rr=[]; cases=[]
    with (HERE/'kernel_cells.csv').open() as f: cells=list(csv.DictReader(f))
    for N in (512,2048,8192):
        rows=sorted([r for r in cells if int(r['n'])==N],key=lambda r:tuple(int(r[k]) for k in ['channel','start_state','end_state']))
        F={x:np.array([float(r[x]) for r in rows]).reshape(37,2,2) for x in ['Fhat','joint_lo','joint_hi']}
        hat,lo,hi=(hscore(F[x]) for x in ['Fhat','joint_lo','joint_hi'])
        assert np.all(lo<=truth+1e-7) and np.all(hi>=truth-1e-7)
        feasible=truth<=THRESHOLD; est=hat<=THRESHOLD
        rr.append(dict(N=N,n_starts=len(hops),exact_feasible=int(feasible.sum()),point_feasible=int(est.sum()),false_feasible=int((est&~feasible).sum()),false_infeasible=int((~est&feasible).sum()),cert_feasible=int((hi<=THRESHOLD).sum()),cert_infeasible=int((lo>THRESHOLD).sum()),unresolved=int(((lo<=THRESHOLD)&(hi>THRESHOLD)).sum())))
        for start,map_ in [(closest,used),(57344,used),(57344,tuple(k for k in used if k!=1))]:
            h=horizon(map_,start)
            cases.append(dict(N=N,start=start,channels=len(map_),exact_ppm=score(exact,h).mean()*1e6,point_ppm=score(F['Fhat'],h).mean()*1e6,lo_ppm=score(F['joint_lo'],h).mean()*1e6,hi_ppm=score(F['joint_hi'],h).mean()*1e6))
    for name,data in [('fullmap_threshold_scan.csv',rr),('threshold_examples.csv',cases)]:
        with (HERE/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for r in rr+cases: print(r)
if __name__=='__main__': main()
