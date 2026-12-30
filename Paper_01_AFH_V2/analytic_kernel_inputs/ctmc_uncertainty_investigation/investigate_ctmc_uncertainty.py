#!/usr/bin/env python3
"""Targeted finite-scenario fixed-map DATA uncertainty audit; no controller rerun."""
from __future__ import annotations
import csv
from pathlib import Path
import sys
import argparse
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
INPUT=HERE.parent
sys.path.insert(0,str(INPUT/'correlation_investigation'))
sys.path.insert(0,str(INPUT.parent/'clarity_review_markov_kernel'))
from investigate_correlation import AA, HORIZON, csa2_channels, horizon, matrices, describe
from verify_occupancy_kernel import transition, occupancy_density

PPM=1e6; EPS=100.; W=.56; DELTA=1.
PS=(.05,.1,.15)
TAUS=(1.,2.,4.,8.)
CORE=list((p,t) for p in PS for t in TAUS[:3])
EXT=list((p,t) for p in PS for t in TAUS)
NOMINAL=(.1,2.)
STARTS=(1000,15567,57344)
ALL=tuple(range(37))
USED={-1:ALL,**{e:tuple(k for k in ALL if k!=e) for e in ALL}}
SETS={'core_9':CORE,'extended_12':EXT}


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare_phy():
    rows=sorted([r for r in read_csv(INPUT/'20_channel_link_external_only.csv')
                 if r['activity_state']=='ext_off_local_off'],key=lambda r:int(r['channel']))
    assert [int(r['channel']) for r in rows]==list(range(37))
    lut=sorted([r for r in read_csv(INPUT/'paper01_gfsk_per.csv')
                if int(r['bit_block_length'])==560],key=lambda r:float(r['sinr_db']))
    snr=np.array([float(r['sinr_db']) for r in lut])
    q=logit(np.clip([float(r['per_jeffreys']) for r in lut],1e-12,1-1e-12))
    S,N,J=[1e-3*10**(np.array([float(r[c]) for r in rows])/10) for c in
           ('desired_data_dbm','noise_earbud_dbm','external_earbud_on_dbm')]
    def d(k,u):
        return expit(np.interp(10*np.log10(S[k]/(N[k]+J[k]*u)),snr,q))
    knots=[[] if J[k]==0 else [float(z) for z in ((S[k]/10**(snr/10)-N[k])/J[k]) if 0<z<1]
           for k in ALL]
    return d,knots


def exact_matrices(p,tau,d,knots):
    a,b=p*W/tau,(1-p)*W/tau
    out=[]; errors=[]
    for k in ALL:
        q0,q1=d(k,0.),d(k,1.)
        assert q1>=q0
        if q0==q1:
            out.append(q0*transition(p,tau,DELTA));errors.append(0.);continue
        atoms=np.diag([q0*np.exp(-a),q1*np.exp(-b)])
        cont,err=quad_vec(lambda u:d(k,u)*occupancy_density(u,a,b),0.,1.,
                          points=knots[k],epsabs=5e-13,epsrel=5e-13,limit=400)
        out.append((atoms+cont)@transition(p,tau,DELTA-W));errors.append(err)
    F=np.array(out)
    assert np.min(F)>=-1e-14 and np.max(F-transition(p,tau,DELTA))<=1e-13
    return F,max(errors)


def risk(F,p,hops):
    r=np.broadcast_to([1-p,p],(len(hops),2)).copy()
    for j in range(hops.shape[1]):r=np.einsum('...i,...ij->...j',r,F[hops[:,j]])
    return r@np.ones(2)


def choose(values):
    """Max-cardinality then minimum risk, deterministic enabled-tuple tie break."""
    feasible=[e for e,v in values.items() if v<=EPS]
    if feasible:
        if -1 in feasible:return -1,True
        return min(feasible,key=lambda e:(values[e],USED[e])),True
    return min(values,key=lambda e:(values[e],USED[e])),False


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skip-all37-scan',action='store_true')
    args=ap.parse_args()
    d,knots=prepare_phy()
    scenario_F={}
    cell_rows=[]; rows=[]; selections=[]; allscan=[]; lines=[]
    def report(s=''):
        print(s,flush=True);lines.append(s)
    report('Finite scenario CTMC-parameter uncertainty, external DATA only; ppm = expected misses per million payloads.')
    report(f'Core p={PS}, tau={TAUS[:3]} ms (9 scenarios); extended includes tau=8 ms (12).')
    report('Known synthetic PHY; stationary start for each p; fixed 50-event horizon; AA 0x8e89bed6; 37+1 exclusion maps.')
    report('Diagnostic selection: maximum feasible cardinality then minimum nominal/worst-case DATA risk; no ACK or duplicate objective.')
    for p,tau in EXT:
        F,err=exact_matrices(p,tau,d,knots)
        scenario_F[p,tau]=F
        q=np.array([1-p,p])@F@np.ones(2)
        for k in ALL:
            cell_rows.append(dict(p=p,tau_ms=tau,channel=k,F00=F[k,0,0],F01=F[k,0,1],F10=F[k,1,0],F11=F[k,1,1],marginal=q[k],max_quadrature_reported_error=err))
    delta=np.max(abs(scenario_F[NOMINAL]-matrices()[2.]))
    assert delta<1e-12
    report(f'Nominal exact F parity with previously validated table: max abs diff={delta:.3g}.')
    for start in STARTS:
        h={e:horizon(used,start) for e,used in USED.items()}
        vals={}
        for (p,tau),F in scenario_F.items():
            for e,hops in h.items():
                rr=risk(F,p,hops)
                r=PPM*rr.mean()
                vals[e,p,tau]=r
                rows.append(dict(start=start,excluded_channel=e,channels=len(USED[e]),p=p,tau_ms=tau,risk_ppm=r,
                                 peak_event_risk_ppm=PPM*rr.max(),feasible=r<=EPS))
        nominal={e:vals[e,*NOMINAL] for e in USED}
        en,fn=choose(nominal)
        report(f'\nStart={start}; zero exclusion nominal {nominal[-1]:.10g} ppm, nominal chosen exclusion={en} (−1 means all37), risk={nominal[en]:.10g} ppm.')
        for name,scens in SETS.items():
            worst={e:max(vals[e,*pt] for pt in scens) for e in USED}
            argmax={e:max(scens,key=lambda pt:vals[e,*pt]) for e in USED}
            er,fr=choose(worst)
            for policy,e,feasible in [('nominal',en,fn),('finite_robust',er,fr)]:
                selections.append(dict(start=start,scenario_set=name,policy=policy,excluded_channel=e,channels=len(USED[e]),
                                       nominal_ppm=nominal[e],worst_ppm=worst[e],worst_p=argmax[e][0],worst_tau_ms=argmax[e][1],
                                       nominal_feasible=nominal[e]<=EPS,all_scenarios_feasible=worst[e]<=EPS,
                                       objective_feasible=feasible,
                                       nominal_feasible_candidates=sum(v<=EPS for v in nominal.values()),
                                       all_scenarios_feasible_candidates=sum(v<=EPS for v in worst.values())))
            report(f'  {name}: all37 worst={worst[-1]:.9g} ppm at {argmax[-1]}; nominal choice worst={worst[en]:.9g}; '
                   f'robust choice exclusion={er}, nominal={nominal[er]:.9g}, worst={worst[er]:.9g} at {argmax[er]}; '
                   f'robust feasible candidates={sum(v<=EPS for v in worst.values())}/{len(USED)}.')
            # Highlight the best one-exclusion map irrespective of whether full map passes.
            e1=min(ALL,key=lambda e:(worst[e],USED[e]))
            report(f'    best worst-case K36 exclusion={e1}, nominal={nominal[e1]:.9g}, worst={worst[e1]:.9g} ppm at {argmax[e1]}.')
        report('  all37 scenario risks: '+'; '.join(f'p{p:g}/tau{tau:g}={vals[-1,p,tau]:.6g}' for p,tau in EXT)+' ppm.')
    if not args.skip_all37_scan:
        report('\nAll37 diagnostic full 65,536 phase scan (50-event circular horizons):')
        hops=horizon(ALL,0,65536)
        r={}
        for (p,tau),F in scenario_F.items():
            event=PPM*risk(F,p,hops)
            cs=np.r_[0,np.cumsum(np.r_[event,event[:HORIZON-1]])]
            arr=(cs[HORIZON:]-cs[:-HORIZON])/HORIZON
            r[p,tau]=arr
            allscan.append(dict(set='single_scenario',p=p,tau_ms=tau,feasible_starts=int(np.sum(arr<=EPS)),
                                infeasible_starts=int(np.sum(arr>EPS)),nominal_feasible_but_not_this=int(np.sum((r[NOMINAL]<=EPS)&(arr>EPS))) if NOMINAL in r else '',
                                max_risk_ppm=arr.max(),argmax_start=int(np.argmax(arr))))
        nominal=r[NOMINAL]
        for name,scens in SETS.items():
            worst=np.max([r[pt] for pt in scens],axis=0)
            n_nom=int(np.sum(nominal<=EPS)); n_rob=int(np.sum(worst<=EPS))
            bad=int(np.sum((nominal<=EPS)&(worst>EPS)))
            allscan.append(dict(set=name,p='',tau_ms='',feasible_starts=n_rob,infeasible_starts=len(worst)-n_rob,
                                nominal_feasible_but_not_this=bad,max_risk_ppm=worst.max(),argmax_start=int(np.argmax(worst))))
            report(f'  {name}: nominal feasible {n_nom}/65536; all-scenario feasible {n_rob}/65536; '
                   f'{bad} nominal-feasible starts violate at least one listed scenario; max worst {worst.max():.9g} ppm.')
        # Ensure nominal-feasible comparisons are filled consistently for scenarios before nominal generation too.
        for row in allscan:
            if row['set']=='single_scenario':
                arr=r[row['p'],row['tau_ms']]
                row['nominal_feasible_but_not_this']=int(np.sum((nominal<=EPS)&(arr>EPS)))
        write_csv('all37_full_phase_scan.csv',allscan)
    write_csv('matrix_grid.csv',cell_rows)
    write_csv('targeted_map_scores.csv',rows)
    write_csv('targeted_map_selections.csv',selections)
    (HERE/'results.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
