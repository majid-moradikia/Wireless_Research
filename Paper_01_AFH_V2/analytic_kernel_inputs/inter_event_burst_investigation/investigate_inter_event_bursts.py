#!/usr/bin/env python3
"""Exact external DATA inter-event burst diagnostics for original CSA #2 fixed maps."""
from __future__ import annotations
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
INPUT=HERE.parent
sys.path.insert(0,str(INPUT/'correlation_investigation'))
from investigate_correlation import AA,PI,ONE,TAUS,horizon,matrices,describe

ISO=10.; SE=1.; S=4; GUARD=ISO-S*SE
MAPS={'all37':tuple(range(37)),
      'K36_exclude1':tuple(k for k in range(37) if k!=1),
      'K36_exclude14':tuple(k for k in range(37) if k!=14)}
# Target prior study's nominal, near-boundary and rejected full-map starts.
CASES=((1000,'all37'),(15567,'all37'),(15567,'K36_exclude14'),
       (57344,'all37'),(57344,'K36_exclude1'))
HORIZONS=(50,500)
PPM=1e6


def transition(t,tau):
    J=np.outer(ONE,PI)
    return J+np.exp(-t/tau)*(np.eye(2)-J)


def event_kernels(F,hops,tau):
    """From event start n to n+1, miss L and delivery-success complement Q."""
    L=np.broadcast_to(np.eye(2),(len(hops),2,2)).copy()
    for j in range(hops.shape[1]):L=L@F[hops[:,j]]
    L=L@transition(GUARD,tau)
    T=transition(ISO,tau)
    Q=T[None,:,:]-L
    assert L.min()>=-1e-13 and Q.min()>=-1e-13
    assert np.max(abs((L+Q).sum(-1)-1))<1e-12
    return L,Q,T


def count_pgf(L,Q,prior):
    """Coefficient rows of the noncommutative matrix PGF product."""
    H,nz=L.shape[:2]
    c=np.zeros((H+1,nz));c[0,:]=prior
    for i in range(H):
        next=np.zeros_like(c)
        next[:i+1]=c[:i+1]@Q[i]
        next[1:i+2]+=c[:i+1]@L[i]
        c=next
    pmf=c.sum(-1)
    assert abs(pmf.sum()-1)<1e-11 and pmf.min()>=-1e-13
    return pmf


def run_probability(L,Q,prior,r):
    """Exact probability of at least one run >=r, with absorbing RF-aware state."""
    H,nz=L.shape[:2]
    current=np.zeros((r,nz));current[0]=prior
    absorbed=np.zeros(nz)
    for i in range(H):
        nxt=np.zeros_like(current)
        nxt[0]=current.sum(0)@Q[i]
        nxt[1:]=current[:-1]@L[i]
        absorbed=absorbed@(L[i]+Q[i])+current[-1]@L[i]
        current=nxt
    assert abs(current.sum()+absorbed.sum()-1)<1e-11
    return float(absorbed.sum())


def moments(L,Q,prior):
    """Falling-factorial moment recursion, independent of count coefficient DP."""
    p=prior.copy();g1=np.zeros_like(p);g2=np.zeros_like(p)
    for l,q in zip(L,Q):
        T=l+q
        g2=g2@T+2*g1@l
        g1=g1@T+p@l
        p=p@T
    mu=g1.sum();second=g2.sum()+mu
    return float(mu),float(second-mu*mu),float(g2.sum())


def adjacent(L,prior):
    n=len(L);q=prior@L@np.ones(L.shape[1])
    p2=prior@(L[:-1]@L[1:])@np.ones(L.shape[1])
    p3=prior@(L[:-2]@L[1:-1]@L[2:])@np.ones(L.shape[1])
    return q,p2,p3


def explicit_binary_enumeration(L,Q,prior):
    """Independent exponential audit for tiny horizon only."""
    H=len(L);pmf=np.zeros(H+1);runs=np.zeros(3);pair=np.zeros(max(0,H-1))
    for flags in product((0,1),repeat=H):
        p=prior.copy()
        for i,miss in enumerate(flags):p=p@(L[i] if miss else Q[i])
        w=p.sum();pmf[sum(flags)]+=w
        for r in (1,2,3):
            if any(all(flags[j:j+r]) for j in range(H-r+1)):runs[r-1]+=w
        for j in range(H-1):
            if flags[j] and flags[j+1]:pair[j]+=w
    return pmf,runs,pair


def pair_moment_identity(L,prior,T):
    """Direct all-pairs covariance check for H=50."""
    H=len(L);q=prior@L@np.ones(L.shape[1]);joint=0.;cov=0.;rho=0.
    for i in range(H-1):
        a=prior@L[i]
        for j in range(i+1,H):
            p=a@L[j]@np.ones(L.shape[1]);joint+=p;cov+=p-q[i]*q[j]
            a=a@T
    return float(q.sum()),float(np.sum(q*(1-q))+2*cov),float(2*joint)


def evaluate(L,Q,T):
    q,p2,p3=adjacent(L,PI)
    # A time-inhomogeneous independent-event comparator retains every
    # actual calendar-phase marginal, rather than substituting mean q.
    Li=q[:,None,None];Qi=1-Li;Iprior=np.ones(1)
    pmf=count_pgf(L,Q,PI);pmfi=count_pgf(Li,Qi,Iprior)
    mu,var,fact=moments(L,Q,PI);mui,vari,facti=moments(Li,Qi,Iprior)
    k=np.arange(len(pmf))
    np.testing.assert_allclose(pmf@k,mu,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(pmf@(k*k)-mu*mu,var,rtol=1e-9,atol=1e-14)
    np.testing.assert_allclose(q.sum(),mu,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(pmfi@k,mui,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(vari,np.sum(q*(1-q)),rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(mui,mu,rtol=1e-10,atol=1e-14)
    if len(L)==50:
        mu2,var2,fac2=pair_moment_identity(L,PI,T)
        np.testing.assert_allclose([mu,var,fact],[mu2,var2,fac2],rtol=1e-10,atol=1e-14)
    run=np.array([run_probability(L,Q,PI,r) for r in (1,2,3)])
    runi=np.array([run_probability(Li,Qi,Iprior,r) for r in (1,2,3)])
    np.testing.assert_allclose(run[0],pmf[1:].sum(),rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(runi[0],pmfi[1:].sum(),rtol=1e-10,atol=1e-14)
    epair=q[:-1]*q[1:];etriple=q[:-2]*q[1:-1]*q[2:]
    # Tiny-horizon independent exhaustive binary enumeration, using the
    # first six real events of each result, not synthetic probabilities.
    m=min(6,len(L));p,r,pp=explicit_binary_enumeration(L[:m],Q[:m],PI)
    np.testing.assert_allclose(p,count_pgf(L[:m],Q[:m],PI),rtol=1e-9,atol=1e-30)
    np.testing.assert_allclose(r,[run_probability(L[:m],Q[:m],PI,z) for z in (1,2,3)],rtol=1e-9,atol=1e-30)
    np.testing.assert_allclose(pp,p2[:m-1],rtol=1e-9,atol=1e-30)
    return dict(q=q,p2=p2,p3=p3,epair=epair,etriple=etriple,pmf=pmf,pmfi=pmfi,
                mu=mu,var=var,vari=vari,run=run,runi=runi)


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    Fs=matrices()
    rows=[];pairs=[];pmfs=[];scans=[];lines=[]
    def report(s=''):
        print(s,flush=True);lines.append(s)
    report('Inter-event DATA missed-delivery bursts, original fixed maps and calibrated deterministic kernels.')
    report('p=.1; tau=.25,2,8 ms; DATA=0.56 ms; 4 opportunities ×1ms; ISO interval=10ms; 6ms extra guard.')
    report('Event miss kernel L_n=(product F_h) P(6ms); delivery-success Q_n=P(10ms)-L_n.')
    report('IID comparators use actual per-phase event miss probability q_n; no ACK or duplicate model.')
    # All37 scan over 16-bit counter phases, cyclic adjacent pairs/triples.
    fullh=horizon(MAPS['all37'],0,65536)
    scan_example={};triplet_example={}
    for tau,F in Fs.items():
        L,Q,T=event_kernels(F,fullh,tau)
        q=PI@L@ONE
        Lnext=np.roll(L,-1,axis=0);Lnext2=np.roll(L,-2,axis=0)
        two=PI@(L@Lnext)@ONE;three=PI@(L@Lnext@Lnext2)@ONE
        qi=q*np.roll(q,-1);qii=qi*np.roll(q,-2)
        i=int(np.argmax(two))
        j=int(np.argmax(two-qi));k=int(np.argmax(three-qii));kt=int(np.argmax(three))
        # Select largest difference for each tau; fixed example at nominal
        # tau below, included in all three correlation-time comparisons.
        scan_example[tau]=j;triplet_example[tau]=k
        scans.append(dict(tau_ms=tau,n_phases=len(L),mean_event_miss_ppm=q.mean()*PPM,
                          mean_adjacent_pair_ppm=two.mean()*PPM,mean_independent_pair_ppm=qi.mean()*PPM,
                          pair_ratio=two.mean()/qi.mean(),mean_adjacent_triple_ppm=three.mean()*PPM,
                          mean_independent_triple_ppm=qii.mean()*PPM,triple_ratio=three.mean()/qii.mean(),
                          max_pair_start=i,max_pair_ppm=PPM*two[i],independent_at_max_pair_ppm=PPM*qi[i],
                          max_pair_gap_start=j,max_pair_gap_ppm=PPM*(two[j]-qi[j]),
                          actual_pair_at_max_gap_ppm=PPM*two[j],iid_pair_at_max_gap_ppm=PPM*qi[j],
                          hops0=describe(fullh[j]),hops1=describe(fullh[(j+1)%65536]),
                          max_triple_start=kt,max_triple_ppm=PPM*three[kt],iid_at_max_triple_ppm=PPM*qii[kt],
                          max_triple_gap_start=k,max_triple_gap_ppm=PPM*(three[k]-qii[k]),
                          actual_triple_at_max_gap_ppm=PPM*three[k],iid_triple_at_max_gap_ppm=PPM*qii[k],
                          triple_hops0=describe(fullh[k]),triple_hops1=describe(fullh[(k+1)%65536]),
                          triple_hops2=describe(fullh[(k+2)%65536])))
        report(f'All37 phases tau={tau:g}: mean event miss={q.mean()*PPM:.9g} ppm; mean adjacent pair={two.mean()*PPM:.9g} ppm, '
               f'IID={qi.mean()*PPM:.9g} ppm, ratio={two.mean()/qi.mean():.9g}; triple ratio={three.mean()/qii.mean():.9g}. '
               f'Max pair gap at counter{j}, actual/IID pair={two[j]*PPM:.9g}/{qi[j]*PPM:.9g} ppm; '
               f'max triple gap at {k}, actual/IID triple={three[k]*PPM:.9g}/{qii[k]*PPM:.9g} ppm.')
    selected=scan_example[2.]
    allcases=CASES+((selected,'all37'),(selected,'K36_exclude1'),(selected,'K36_exclude14'),(triplet_example[2.],'all37'))
    for tau,F in Fs.items():
        report(f'\nTau={tau:g} ms')
        for start,mname in allcases:
            for H in HORIZONS:
                hops=horizon(MAPS[mname],start,H)
                L,Q,T=event_kernels(F,hops,tau)
                out=evaluate(L,Q,T)
                q,p2,p3,epair,etriple=[out[z] for z in ('q','p2','p3','epair','etriple')]
                run,runi=out['run'],out['runi']
                i=int(np.argmax(p2))
                row=dict(tau_ms=tau,start=start,map=mname,H=H,mean_event_miss_ppm=q.mean()*PPM,
                         expected_misses=out['mu'],count_variance=out['var'],iid_count_variance=out['vari'],
                         variance_ratio=out['var']/out['vari'],expected_adjacent_pairs=p2.sum(),iid_expected_adjacent_pairs=epair.sum(),
                         pair_ratio=p2.sum()/epair.sum(),
                         expected_adjacent_triples=p3.sum(),iid_expected_adjacent_triples=etriple.sum(),
                         triple_ratio=p3.sum()/etriple.sum(),
                         P_any_miss=run[0],iid_P_any_miss=runi[0],
                         P_any_run_ge2=run[1],iid_P_any_run_ge2=runi[1],
                         P_any_run_ge3=run[2],iid_P_any_run_ge3=runi[2],
                         max_adjacent_pair_counter=(start+i)%65536,max_adjacent_pair_ppm=p2[i]*PPM,
                         iid_at_max_pair_ppm=epair[i]*PPM,
                         q_n_at_max_pair=q[i],q_next_at_max_pair=q[i+1],
                         conditional_next_miss_given_current=p2[i]/q[i],
                         hops_n=describe(hops[i]),hops_next=describe(hops[i+1]))
                rows.append(row)
                if H==50:
                    for j in range(H-1):
                        pairs.append(dict(tau_ms=tau,start=start,map=mname,counter=(start+j)%65536,
                                          q_n=q[j],q_next=q[j+1],P_both=p2[j],iid_both=epair[j],
                                          conditional_next_given_miss=p2[j]/q[j],
                                          hops_n=describe(hops[j]),hops_next=describe(hops[j+1])))
                for j,(a,b) in enumerate(zip(out['pmf'],out['pmfi'])):
                    pmfs.append(dict(tau_ms=tau,start=start,map=mname,H=H,miss_count=j,probability=a,iid_probability=b))
                report(f'  start {start}, {mname}, H={H}: mean event {row["mean_event_miss_ppm"]:.7g} ppm; '
                       f'E[count]={row["expected_misses"]:.7g}; variance/ind={row["variance_ratio"]:.7g}; '
                       f'pair ratio={row["pair_ratio"]:.7g}; triple ratio={row["triple_ratio"]:.7g}; '
                       f'P(any)={run[0]:.7g}/{runi[0]:.7g}; P(run2)={run[1]:.7g}/{runi[1]:.7g}; P(run3)={run[2]:.7g}/{runi[2]:.7g}.')
    report('\nAll PGF coefficients, factorial moments, adjacent moments, tiny-horizon exhaustive enumeration and run automata validated.')
    write_csv('phase_scan_summary.csv',scans);write_csv('horizon_burst_summary.csv',rows)
    write_csv('adjacent_pairs_H50.csv',pairs);write_csv('miss_count_pmf.csv',pmfs)
    (HERE/'results.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
