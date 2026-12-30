"""Check exact pair identity and general lower/upper bound on nominal deterministic DATA kernels.
Run after validate_actual_per.py from the first analytical validation checkpoint.
"""
from pathlib import Path
import numpy as np
import pandas as pd
df=pd.read_csv(Path(__file__).resolve().parent.parent/'analytic_actual_per_validation.csv')
pi=np.array([.9,.1]); one=np.ones(2); rng=np.random.default_rng(99)
for tau,a in df.groupby('tau_ms'):
    F=a.sort_values('channel')[['F00','F01','F10','F11']].values.reshape(-1,2,2)
    f=F@one; q=f@pi; delta=f[:,1]-f[:,0]; c=np.exp(-.44/tau)
    pair=np.einsum('i,kij,ljm,m->kl',pi,F,F,one)
    expected=q[:,None]*q[None,:]+.09*c*delta[:,None]*delta[None,:]
    seq=rng.integers(0,37,size=(10000,4)); M=np.tile(pi,(len(seq),1))
    for j in range(4): M=np.einsum('ni,nij->nj',M,F[seq[:,j]])
    r=M.sum(1); I=q[seq].prod(1); U=q[seq[:,0]]*np.prod(q[seq[:,1:]]+c*.9*delta[seq[:,1:]],axis=1)
    print('tau:',tau, 'max pair identity abs error',np.max(abs(pair-expected)), 'min_delta',delta.min(),'max lower-bound violation',np.max(I-r),'max upper-bound violation',np.max(r-U))
    assert np.max(abs(pair-expected))<1e-12 and np.max(I-r)<1e-12 and np.max(r-U)<1e-12
