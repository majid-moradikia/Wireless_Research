#!/usr/bin/env python3
"""Stationary pathwise CTMC dominance: continuous p/tau box risk brackets."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from investigate_ctmc_uncertainty import (HERE, PS, TAUS, W, DELTA, ALL, USED, PPM, EPS,
                                          exact_matrices, prepare_phy, horizon, risk,
                                          read_csv,write_csv)

P_LO,P_HI=.05,.15
TAU_LO,TAU_HI=1.,4.
PARTS=(1,4,16)
STARTS=(15567,57344,1000)
# Chosen earlier by exhaustive finite nine-scenario grid, max feasible K then min max DATA risk.
SHOW={15567:(-1,14),57344:(-1,1),1000:(-1,2)}


def score_maps(F,p,hops):
    return {s:{e:PPM*risk(F,p,h).mean() for e,h in hm.items()} for s,hm in hops.items()}


def main():
    d,knots=prepare_phy()
    H={s:{e:horizon(used,s) for e,used in USED.items()} for s in STARTS}
    # Cache exact matrix sets for all dominance and in-box grid-point parameters.
    cache={}
    def scores(p,t):
        pt=(float(p),float(t))
        if pt not in cache:
            F,err=exact_matrices(*pt,d,knots)
            cache[pt]=score_maps(F,p,H)
        return cache[pt]
    rows=[]; cells=[]; selections=[]; lines=[]
    prev_upper={};prev_lower={}
    def report(s=''):
        print(s,flush=True);lines.append(s)
    report('Continuous CTMC box dominance, external DATA only; ppm expected misses per million payloads.')
    report('Box p=[0.05,0.15], tau=[1,4] ms. All37 and all 37 single exclusions, fixed 50-event horizons.')
    report('Pathwise domination in each tau interval [a,b]: OFF->ON lambda*=p_hi/a, ON->OFF mu*=(1-p_hi)/b.')
    report('Equivalent dominating p*=lambda/(lambda+mu), tau*=1/(lambda+mu) (may lie outside the box).')
    report('Grid lower = maximum of original nine in-box scenarios; refined lower includes p_hi at partition edges.')
    report('Certified feasible iff continuous upper <=100 ppm; certified infeasible iff lower >100 ppm; otherwise unresolved.')
    grid=[scores(p,t) for p in PS for t in TAUS[:3]]
    base_lower={s:{e:max(g[s][e] for g in grid) for e in USED} for s in STARTS}
    for n in PARTS:
        edges=np.linspace(TAU_LO,TAU_HI,n+1)
        dom=[]
        inside=[scores(P_HI,t) for t in edges]
        for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            la=P_HI/a; mu=(1-P_HI)/b; pin=la/(la+mu); tauin=1/(la+mu)
            assert pin>=P_HI
            val=scores(pin,tauin)
            dom.append(val)
            for start in STARTS:
                for e in USED:
                    cells.append(dict(n_cells=n,interval=i,tau_left_ms=a,tau_right_ms=b,lambda_up_per_ms=la,mu_down_per_ms=mu,
                                      dominating_p=pin,dominating_tau_ms=tauin,start=start,excluded_channel=e,
                                      risk_upper_ppm=val[start][e]))
        report(f'\n{n} tau cells')
        for start in STARTS:
            lowers={e:max(base_lower[start][e],*(x[start][e] for x in inside)) for e in USED}
            uppers={e:max(x[start][e] for x in dom) for e in USED}
            argmax={e:int(np.argmax([x[start][e] for x in dom])) for e in USED}
            for e in USED:
                assert uppers[e]>=lowers[e]-1e-7
                if (start,e) in prev_upper:
                    assert uppers[e]<=prev_upper[start,e]+1e-7
                    assert lowers[e]>=prev_lower[start,e]-1e-7
                prev_upper[start,e]=uppers[e]
                prev_lower[start,e]=lowers[e]
                status='cert_feasible' if uppers[e]<=EPS else 'cert_infeasible' if lowers[e]>EPS else 'unresolved'
                rows.append(dict(n_cells=n,start=start,excluded_channel=e,channels=len(USED[e]),grid_9_lower_ppm=base_lower[start][e],
                                 refined_grid_lower_ppm=lowers[e],continuous_upper_ppm=uppers[e],
                                 bracket_width_ppm=uppers[e]-lowers[e],max_upper_interval=argmax[e],status=status))
            feasible=[e for e in USED if uppers[e]<=EPS]
            infeasible=[e for e in USED if lowers[e]>EPS]
            if feasible:
                choice=-1 if -1 in feasible else min(feasible,key=lambda e:(uppers[e],USED[e]))
                # Certify minimum worst-case risk within that K only if its
                # upper is <= every other fixed-map lower; uncertain
                # feasibility of competitors can be included conservatively.
                others=[e for e in USED if e!=choice and len(USED[e])==len(USED[choice])]
                competitor_low=min((lowers[e] for e in others),default=np.inf)
                proven_risk_minimum=uppers[choice]<=competitor_low
                # Cardinality cert if no larger map unresolved; if full map
                # lower <= threshold and upper >, preserve "not established".
                cardinality_proven=choice==-1 or -1 in infeasible
            else:
                choice=min(uppers,key=lambda e:(uppers[e],USED[e]));competitor_low=np.nan
                proven_risk_minimum=False;cardinality_proven=False
            selections.append(dict(n_cells=n,start=start,excluded_channel=choice,channels=len(USED[choice]),
                                   refined_grid_lower_ppm=lowers[choice],continuous_upper_ppm=uppers[choice],
                                   feasible_certified_count=len(feasible),infeasible_certified_count=len(infeasible),
                                   unresolved_count=len(USED)-len(feasible)-len(infeasible),
                                   cardinality_max_certified=cardinality_proven,
                                   same_K_minimax_risk_certified=proven_risk_minimum,
                                   other_same_K_min_lower_ppm=competitor_low))
            report(f'  start {start}: certified feasible/infeasible/unresolved={len(feasible)}/{len(infeasible)}/{len(USED)-len(feasible)-len(infeasible)}; '
                   f'choice exclude {choice}, bracket [{lowers[choice]:.9g}, {uppers[choice]:.9g}] ppm, '
                   f'K max proven={cardinality_proven}, same-K minimax proven={proven_risk_minimum}.')
            for e in SHOW[start]:
                i=argmax[e]
                a,b=edges[i],edges[i+1]
                la,mu=P_HI/a,(1-P_HI)/b
                report(f'    exclude {e}: original grid lower={base_lower[start][e]:.9g}, refined lower={lowers[e]:.9g}, '
                       f'continuous upper={uppers[e]:.9g} ppm, max cell [{a:g},{b:g}], p*={la/(la+mu):.7g},tau*={1/(la+mu):.7g} ms.')
    write_csv('continuous_box_brackets.csv',rows)
    write_csv('continuous_box_cells.csv',cells)
    write_csv('continuous_box_selections.csv',selections)
    report('\nAll brackets contain their grid evaluations, and nested partitions tighten all 114 map/start brackets.')
    (HERE/'continuous_results.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
