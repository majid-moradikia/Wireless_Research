"""Nonmonotone trajectory-reward theory, exact small-grid numerical validation.

Time in microseconds. All path rewards synthetic diagnostics, NOT waveform data.
No assumptions of path reversal, monotone PER, or iid bits/attempt errors.
"""
import itertools, math, json, pathlib
import numpy as np
P0=pathlib.Path(__file__).resolve().parent

def transition(p,tau,t):
    a=-np.expm1(-t/tau)
    return np.array([[1-p*a,p*a],[(1-p)*a,1-(1-p)*a]])

def transition_envelope(box,t):
    """For rectangle p=[pl,pu], tau=[tl,tu], exact entrywise min/max."""
    pl,pu,tl,tu=box; assert 0<=pl<=pu<=1 and 0<tl<=tu
    alo=-np.expm1(-t/tu); ahi=-np.expm1(-t/tl)
    lower=np.array([[1-pu*ahi,pl*alo],[(1-pu)*alo,1-(1-pl)*ahi]])
    upper=np.array([[1-pl*alo,pu*ahi],[(1-pl)*ahi,1-(1-pu)*alo]])
    return lower,upper

def path_arrays(n):
    x=np.array(list(itertools.product([0,1],repeat=n+1)),dtype=np.int64)
    return x, x[:,:-1], x[:,1:]

def weighted_kernel(M, x, q):
    """Entrywise nonnegative M can be stochastic or an envelope.
    q is a vector of conditional packet failure rewards for each sampled path.
    """
    w=np.prod(M[x[:,:-1],x[:,1:]],axis=1)*q
    return np.bincount(2*x[:,0]+x[:,-1],weights=w,minlength=4).reshape(2,2)

def score(pi,gates,gap):
    w=pi.copy()
    for G in gates: w=w@G@gap
    return w.sum()

def dependence_bound(pi,gates,gap,tau):
    """Always-valid chain-rule lower/upper, with no sign assumption."""
    p=pi[1]; eta=np.exp(-gap/tau); d=np.array([G.sum(1) for G in gates])
    q=d@pi; delta=d[:,1]-d[:,0]
    low=q+eta*np.minimum(-p*delta,(1-p)*delta)
    high=q+eta*np.maximum(-p*delta,(1-p)*delta)
    return q[0]*np.prod(np.clip(low[1:],0.,1.)), q[0]*np.prod(np.clip(high[1:],0.,1.)),np.prod(q)

def sufficient_positive(pi,G,atol=0):
    """Sufficient one-kernel sign conditions on [p,1].
    Strict check by default; not necessary, not a claim from noisy data.
    """
    p=pi[1]; d=G.sum(1)
    surplus=G[:,1]-p*d
    return bool((d[1]-d[0]>=-atol) and (pi@surplus>=-atol) and (surplus[1]>=-atol))

def covariance_formula(pi,G,H,g,tau):
    p=pi[1]; d=G.sum(1); e=H.sum(1); r=pi@d
    return np.exp(-g/tau)*((pi@G)[1]-p*r)*(e[1]-e[0])

def tests():
    rng=np.random.default_rng(715270)
    # Arbitrary valid rewards, each G <= P(D), include changes of sign.
    ntest=10000; passed_sign=0; neg=0; err=0.; bounds_margin=1.
    for _ in range(ntest):
        p=rng.uniform(.01,.99); tau=rng.uniform(200,8000); pi=np.array([1-p,p])
        Gs=transition(p,tau,570)[None]*rng.uniform(size=(4,2,2)); gap=transition(p,tau,430)
        r=score(pi,Gs,gap)
        lo,hi,iid=dependence_bound(pi,Gs,430,tau)
        assert lo-1e-14<=r<=hi+1e-14
        bounds_margin=min(bounds_margin,float(r-lo),float(hi-r))
        exact=score(pi,Gs[:2],gap)-np.prod(Gs[:2].sum(2)@pi)
        expr=covariance_formula(pi,*Gs[:2],430,tau); err=max(err,abs(exact-expr)); assert abs(exact-expr)<2e-14
        neg+=expr<0
        # Construct maps with sign criteria satisfied, e.g. path rewards
        # only increasing in END-state (both start states also ordered).
        qend=rng.uniform(size=(4,2)); qend.sort(axis=1)
        Gmono=transition(p,tau,570)[None]*qend[:,None,:]
        assert all(sufficient_positive(pi,G,atol=1e-14) for G in Gmono)
        rmono=score(pi,Gmono,gap); _,_,iidmono=dependence_bound(pi,Gmono,430,tau)
        assert rmono+1e-14>=iidmono; passed_sign+=1
    # Counterexample same reward: q=1 iff support origin OFF and end ON.
    p=.1;tau=2000.;pi=np.array([1-p,p]); P=transition(p,tau,570)
    G=np.zeros((2,2));G[0,1]=P[0,1]; gap=transition(p,tau,430)
    iid=(pi@G.sum(1))**2; r=score(pi,[G,G],gap)
    assert r<iid
    print("Arbitrary valid kernel chains:",ntest,"negative two-attempt covariance:",neg,
          "max covariance identity discrepancy:",err,"minimum bound margin:",bounds_margin)
    print("Positive sign-condition checks:",passed_sign)
    print("Nonmonotone reward counterexample (not frozen PHY): IID",iid,"Markov",r,"difference",r-iid)
    import sys
    if '--chain-only' in sys.argv:
        print("PASS chain and sign-condition tests; robust-grid check is in robust_grid_vectorized.py.")
        return
    # Exact toy finite-grid rewards and robust envelope. Grid D=570, 6 increments.
    # 3 explicit blocks; rewards intentionally asymmetric/nonmonotone.
    n=6; paths,*_=path_arrays(n)
    q=np.empty((3,3,len(paths))); bits_weights=np.array([.2,.3,.5])
    jumps=np.sum(paths[:,1:]!=paths[:,:-1],axis=1)
    for b,k in itertools.product(range(3),range(3)):
        base=.08+.08*b+.035*k
        q[b,k]=np.clip(base+.28*(paths[:,0]==(k%2))+.33*(paths[:,-1]==(b%2))
                       +.18*(jumps==(k+1))-.16*(paths[:,1]==paths[:,-2]),0.,1.)
    seqs=((0,1,2,0),(1,0,2,1),(2,2,1,0))
    def kernels(p,tau):
        M=transition(p,tau,570/n)
        return np.array([[weighted_kernel(M,paths,q[b,k]) for k in range(3)] for b in range(3)])
    def evaluate(p,tau,seq,shared=True):
        K=kernels(p,tau); pi=np.array([1-p,p]); Pgap=transition(p,tau,430)
        if shared:return float(sum(w*score(pi,K[b,list(seq)],Pgap) for b,w in enumerate(bits_weights)))
        return float(score(pi,np.einsum('b,bkij->kij',bits_weights,K)[list(seq)],Pgap))
    def enclosure(box,seq,shared=True):
        pl,pu,tl,tu=box; Ms=transition_envelope(box,570/n); gaps=transition_envelope(box,430)
        out=[]
        for M,Pgap,pi in zip(Ms,gaps,(np.array([1-pu,pl]),np.array([1-pl,pu]))):
            K=np.array([[weighted_kernel(M,paths,q[b,k]) for k in range(3)] for b in range(3)])
            if shared: out.append(sum(w*score(pi,K[b,list(seq)],Pgap) for b,w in enumerate(bits_weights)))
            else:out.append(score(pi,np.einsum('b,bkij->kij',bits_weights,K)[list(seq)],Pgap))
        return max(0,float(out[0])),min(1,float(out[1]))
    box=(.06,.15,1200.,3400.); gridp=np.linspace(box[0],box[1],33); gridtau=np.linspace(box[2],box[3],33)
    # Validate all candidate matrices and products at 1089 points.
    lowM,highM=transition_envelope(box,570/n)
    lowGap,highGap=transition_envelope(box,430.)
    for p,tau in itertools.product(gridp,gridtau):
        M=transition(p,tau,570/n); Ggap=transition(p,tau,430)
        assert np.all(M>=lowM-1e-14) and np.all(M<=highM+1e-14)
        assert np.all(Ggap>=lowGap-1e-14) and np.all(Ggap<=highGap+1e-14)
    records=[]
    for seq in seqs:
        for shared in (False,True):
            nominal=evaluate(.1,2000.,seq,shared)
            values=np.array([evaluate(p,tau,seq,shared) for p,tau in itertools.product(gridp,gridtau)])
            l,u=enclosure(box,seq,shared)
            assert l<=values.min()+1e-14 and u>=values.max()-1e-14
            old=1.0
            for split in (1,2,4,8,16,32):
                ps=np.linspace(box[0],box[1],split+1); ts=np.linspace(box[2],box[3],split+1)
                worst_upper=max(enclosure((ps[i],ps[i+1],ts[j],ts[j+1]),seq,shared)[1] for i,j in itertools.product(range(split),repeat=2))
                assert worst_upper<=old+1e-12 and worst_upper>=values.max()-1e-12
                old=worst_upper
                records.append(dict(seq=str(seq),mode='shared' if shared else 'iid_block',split=split,nominal=nominal,dense_grid_sample_max=float(values.max()),robust_upper=worst_upper))
    # Check exact proposal normalization and reweighting at real delta and width using toy paths.
    _,U=transition_envelope(box,570/n); rows=U.sum(1); V=U/rows[:,None]
    assert np.allclose(V.sum(1),1.)
    prob=np.prod(V[paths[:,:-1],paths[:,1:]],axis=1); weights=np.prod(rows[paths[:,:-1]],axis=1)
    assert np.max(np.abs(prob*weights-np.prod(U[paths[:,:-1],paths[:,1:]],axis=1)))<1e-15
    print("Exact normalized-envelope path weights PASS; toy grid 33×33, 3 sequences, 2 block laws, nested partitions.")
    print("Example shared nominal vs iid",evaluate(.1,2000.,seqs[0],True),evaluate(.1,2000.,seqs[0],False))
    for r in records:
        if r['seq']==str(seqs[0]) and r['mode']=='shared':
            print("Robust split",r['split'],"upper",r['robust_upper'],"evaluated lower",r['dense_grid_sample_max'])
    import csv
    with (P0/'robust_envelope_validation.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    # Real finite grid envelope row-sum factor, not a risk result.
    _,Ureal=transition_envelope(box,.125)
    print("Real 4560-step max weight (illustrative box only):",np.max(Ureal.sum(1))**4560)
    print("PASS all analytic tests.")
    (P0/'summary.json').write_text(json.dumps({'num_arbitrary_kernels':ntest,'negative_two_attempt_covariance':int(neg),
     'max_covariance_identity_error':err,'sign_condition_checks':passed_sign,
     'counterexample_iid':float(iid),'counterexample_markov':float(r) if False else float(score(pi,[G,G],gap)),
     'robust_sequences':len(seqs),'parameter_grid_points':len(gridp)*len(gridtau),'grid_increments':n,
     'robust_parameter_box':box,'real_grid_upper_proposal_weight':float(np.max(Ureal.sum(1))**4560)},indent=2))
if __name__=='__main__':tests()
