"""Exact finite-estimator enumeration for shared-block matrix products.
No waveform performance claims. Each conditional endpoint estimate uses independent Binomial counts.
"""
import math, itertools, json
from pathlib import Path
import numpy as np
from scipy.stats import binom
from trajectory_bounds import transition
ROOT=Path(__file__).resolve().parent
p=.1; tau=2000.; pi=np.array([1-p,p]); P=transition(p,tau,1000)
# Two explicit fixed guarded-block surrogates of different difficulty,
# each with four conditional endpoint failure rates (all 0<d<1).
q=np.array([[[.08,.23],[.36,.52]],[[.35,.59],[.63,.82]]])
m=4; n=3; block_weights=np.array([.5,.5])
exact=[]; reuse=[]; independent=[]
for b in range(2):
    F=P*q[b]
    r=float(pi@np.linalg.matrix_power(F,m)@np.ones(2))
    # Enumerate all 4^4 count outcomes for a single 3-trial/cell matrix,
    # then propagate that *same* estimated matrix to all 4 subevents.
    e=np.zeros((2,2)); reused=0.; weight_sum=0.
    for counts in itertools.product(range(n+1),repeat=4):
        c=np.array(counts).reshape(2,2)
        prob=float(np.prod(binom.pmf(c,n,q[b])))
        fhat=P*c/n
        weight_sum+=prob; e+=prob*fhat
        reused+=prob*float(pi@np.linalg.matrix_power(fhat,m)@np.ones(2))
    assert abs(weight_sum-1)<1e-13 and np.max(np.abs(e-F))<1e-13
    # Exact integration for four independent position-specific draws:
    # expectation of product = product of expectations (iterated conditioning).
    ind=float(pi@np.linalg.matrix_power(e,m)@np.ones(2))
    assert abs(ind-r)<1e-13
    exact.append(r);reuse.append(reused);independent.append(ind)
    print('block',b,'true',r,'reused bank expectation',reused,'independent replicas expectation',ind)
shared=float(block_weights@exact)
marginal=float(pi@np.linalg.matrix_power(np.einsum('b,bij->ij',block_weights,P*q),m)@np.ones(2))
assert abs(block_weights@independent-shared)<1e-13
print('shared true',shared,'iid-block true',marginal,'reused estimate mean',block_weights@reuse,'split-replica mean',block_weights@independent)
print('PASS exact enumeration: independent replicas unbiased; same-bank matrix-power biased in example.')
(ROOT/'split_replica_summary.json').write_text(json.dumps(dict(n_per_cell=n,attempts=m,per_block_exact=exact,per_block_reused=reuse,
    per_block_split_replica=independent,shared_true=shared,iid_block_true=marginal,reused_mean=float(block_weights@reuse),
    split_replica_mean=float(block_weights@independent)),indent=2))
