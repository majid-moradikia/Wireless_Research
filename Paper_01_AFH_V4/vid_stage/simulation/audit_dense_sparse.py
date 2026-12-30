"""Pure-Python primary session parity and independent aggregate audit."""
import csv,math,json,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
dense=list(csv.DictReader(open(R/'per_session.csv'))); sparse=list(csv.DictReader(open(R/'primary_sparse_sessions.csv')));d={(x['UID'],x['phase'],x['policy'],x['initial_index']):x for x in dense if x['law']=='high_contiguous'}
keys=['marginal','eligible_current','eligible_next','joint','independent','marginal_A','marginal_B','joint_AB','joint_BA','independent_AB','independent_BA'];err={k:0 for k in keys}
for s in sparse:
    x=d[(s['UID'],s['phase'],s['policy'],s['initial_index'])]
    for k in keys:
        a,b=float(x[k]),float(s[k]);assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-18),(k,a,b);err[k]=max(err[k],abs(a-b))
assert len(d)==len(sparse)==2016
allsummary=list(csv.DictReader(open(R/'figure_data.csv')))
for a in allsummary:
    ss=[r for r in dense if (r['law'],r['policy'])==(a['law'],a['policy'])]
    assert len(ss)==672
    m=lambda k:statistics.mean(float(x[k]) for x in ss)
    close=lambda actual,expected:math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-18)
    for k in keys: assert close(float(a[k]),m(k))
    assert close(float(a['conditional_next_miss']),m('joint')/m('eligible_current'))
    assert close(float(a['enrichment']),m('joint')/m('independent'))
    assert close(float(a['pair_ppm']),m('joint')*1e6)
    assert close(float(a['expected_adjacent_pairs']),m('joint')*(5999*len(ss)))
    assert int(a['adjacent_opportunities'])==5999*len(ss)
print('sparse dense 2016 session parity passed; max absolute probability deviations',err)
print('9 independent aggregate checks passed; total raw sessions:',len(dense))
(R/'dense_sparse_parity.json').write_text(json.dumps({'sparse_dense_primary_session_count':len(sparse),'max_absolute_probability_deviations':err,'independent_aggregate_laws_policies':len(allsummary),'raw_session_count':len(dense)},indent=2)+'\n')
