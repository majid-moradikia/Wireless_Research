"""Independent audit of output aggregations, exact kernels, and pair formula."""
from pathlib import Path
import csv,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C

def audit_kernels():
    b=np.load(ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz')
    for quality in ('high','low'):
        for p in range(3):
            np.testing.assert_allclose(C.kernel_from_q(b['Q_'+quality][p],8000),b['F_'+quality][p],atol=2e-15,rtol=2e-13)
    pi=np.array([.9,.1]); P=C.transition(.1,8000,10000.)
    M=np.diag([0.,1.])@P
    m=pi@M@np.ones(2); j=pi@M@M@np.ones(2)
    np.testing.assert_allclose((m,j),(0.1,.1*(.1+.9*np.exp(-1.25))),atol=2e-15,rtol=2e-13)
    # Resetting the state at event boundaries removes correlated pair excess.
    M0=np.diag([0.,1.])@np.tile(pi,(2,1))
    np.testing.assert_allclose(pi@M0@M0@np.ones(2),m*m,atol=2e-15,rtol=2e-13)
    # Exact ordered products in a hand-built heterogeneous example (one held
    # half contains lower block A risks, other half higher B risks); independent
    # enumeration of all 4 possible ordered distinct-half assignments.
    p2=np.array([.4,.6]); one=np.ones(2)
    blocks_a=np.array([[[.02,.01],[.03,.2]],[[.03,.02],[.07,.1]]]);blocks_b=np.array([[[.1,.02],[.3,.3]],[[.05,.01],[.2,.4]]]);
    # Opposite heterogeneous end event with same distinct-half assignments.
    next_a=np.array([[[.25,.03],[.06,.1]],[[.18,.02],[.10,.3]]]);next_b=np.array([[[.12,.06],[.25,.4]],[[.01,.04],[.03,.3]]]);
    seq=[];sur=[]
    for A,B in [(blocks_a,next_b),(blocks_b,next_a)]:
        for x in A:
            for y in B:
                seq.append(p2@x@y@one);sur.append((p2@x@one)*(p2@y@one))
    ka=blocks_a.mean(0);kb=blocks_b.mean(0);na=next_a.mean(0);nb=next_b.mean(0)
    r=(p2@ka@nb@one+p2@kb@na@one)/2
    q=((p2@ka@one)*(p2@nb@one)+(p2@kb@one)*(p2@na@one))/2
    np.testing.assert_allclose((r,q),(np.mean(seq),np.mean(sur)),atol=2e-15,rtol=2e-13)
    return {'F_rebuilt_from_Q':'PASS','busy_only_pair':float(j),'busy_only_independent':float(m*m),'event_reset_removes_pair_excess':'PASS','heterogeneous_split_pair_enumeration':'PASS'}

def audit_outputs():
    rows=list(csv.DictReader(open(HERE/'per_session.csv'))); agg=list(csv.DictReader(open(HERE/'figure_data.csv')))
    assert len(rows)==3*3*7*3*32 and len(agg)==9
    n=6000; J=32; checks=[]
    keys=[(a['law'],a['policy']) for a in agg]
    assert len(set(keys))==len(keys)
    for a in agg:
        rr=[r for r in rows if (r['law'],r['policy'])==(a['law'],a['policy'])]
        assert len(rr)==21*J and len({(r['UID'],r['phase'],r['initial_counter']) for r in rr})==len(rr)
        m=np.array([float(r['marginal']) for r in rr]);cur=np.array([float(r['eligible_current']) for r in rr]); j=np.array([float(r['joint']) for r in rr]);q=np.array([float(r['independent']) for r in rr]);
        np.testing.assert_allclose(float(a['joint']),j.mean(),atol=1e-18,rtol=1e-13)
        np.testing.assert_allclose(float(a['independent']),q.mean(),atol=1e-18,rtol=1e-13)
        np.testing.assert_allclose(float(a['marginal_ppm']),m.mean()*1e6,atol=1e-14,rtol=1e-13)
        np.testing.assert_allclose(float(a['pair_ppm']),j.mean()*1e6,atol=1e-14,rtol=1e-13)
        np.testing.assert_allclose(float(a['conditional_next_miss']),j.sum()/cur.sum(),atol=1e-15,rtol=1e-13)
        np.testing.assert_allclose(float(a['expected_adjacent_pairs']),j.sum()*(n-1),atol=1e-14,rtol=1e-13)
        np.testing.assert_allclose(float(a['enrichment']),j.sum()/q.sum(),atol=1e-14,rtol=1e-13)
        assert int(a['offered_events'])==len(rr)*n and int(a['adjacent_opportunities'])==len(rr)*(n-1)
        checks.append(a['law']+'_'+a['policy'])
    return {'independent_aggregate_assertions':checks,'all_rows':len(rows)}

if __name__=='__main__':
    ret=audit_kernels()
    if (HERE/'per_session.csv').is_file():ret.update(audit_outputs())
    print(json.dumps(ret,indent=2))
    (HERE/'audit_independent_result.json').write_text(json.dumps(ret,indent=2)+'\n')
