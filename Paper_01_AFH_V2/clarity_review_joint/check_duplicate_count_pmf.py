"""Private synthetic verification: duplicate-count tails vs independent payload-state/count DP."""
import numpy as np


def tail_formula(d,a,alpha):
    S=len(d);U=np.r_[1.,np.cumprod(d)]
    b=U[:-1]*(1-d)*a
    c=a+(1-alpha)*d*(1-a)
    tail=np.zeros(S+1);tail[0]=1.
    for h in range(1,S):
        tail[h]=sum(b[j]*np.prod(c[j+1:j+h]) for j in range(S-h))
    return tail,tail[:-1]-tail[1:]


def independent_dp(d,a,alpha):
    S=len(d)
    # rows U,R,C; column number of duplicates so far; count is emitted
    # whenever pre-attempt R, including a duplicate that confirms delivery.
    p=np.zeros((3,S));p[0,0]=1.
    expected_count=0.
    for s in range(S):
        next_=np.zeros_like(p)
        expected_count+=p[1].sum()
        for j in range(S):
            for state in range(3):
                w=p[state,j]
                if not w:continue
                if state==2:
                    next_[2,j]+=w
                    continue
                dup=j+int(state==1)
                # Explicit branches rather than using closed tail formula.
                for data_ok,p_data in ((True,1-d[s]),(False,d[s])):
                    delivered=(state==1 or data_ok)
                    after=1 if delivered else 0
                    p_resp=1. if data_ok else alpha
                    next_[after,dup]+=w*p_data*(1-p_resp)
                    for response_decoded,p_decode in ((True,1-a[s]),(False,a[s])):
                        final=2 if (delivered and response_decoded) else after
                        next_[final,dup]+=w*p_data*p_resp*p_decode
        p=next_
    pmf=p.sum(axis=0)
    return pmf,expected_count


def check(d,a,alpha):
    tail,pmf=tail_formula(d,a,alpha)
    dp,e_dp=independent_dp(d,a,alpha)
    S=len(d);n=np.arange(S)
    # Tail-sum first and second moment identities.
    mu=tail[1:S].sum()
    second=(tail[1:S]*(2*np.arange(1,S)-1)).sum()
    var=second-mu**2
    errs=[np.max(abs(pmf-dp)),abs(mu-dp@n),abs(second-dp@(n*n)),
          abs(var-(dp@(n*n)-(dp@n)**2)),abs(mu-e_dp),abs(pmf.sum()-1)]
    assert np.min(pmf)>=-1.e-13 and np.max(np.diff(tail))<=1.e-13
    assert max(errs)<1.e-12, (d,a,alpha,errs)
    return max(errs),pmf,mu,second


def main():
    rng=np.random.default_rng(20261229);errs=[];mix=[]
    for rep in range(650):
        S=int(rng.integers(1,9)); d=rng.random(S);a=rng.random(S);alpha=rng.random()
        err,*_=check(d,a,alpha);errs.append(err)
    # Edge conditions: one opportunity; ACK always succeeds/no duplication;
    # DATA always fails/no delivery; initial delivery but all ACK lost;
    # alpha endpoints and all deterministic packet errors.
    cases=[([0.],[1.],0.),([0.,1.,1.,1.],[1.,1.,1.,1.],0.),
           ([0.,1.,1.,1.],[1.,0.,0.,0.],1.),([0.,0.,0.,0.],[0.,0.,0.,0.],1.),
           ([1.,1.,1.,1.],[1.,1.,1.,1.],0.),([0.,0.,0.,0.],[1.,1.,1.,1.],1.)]
    for d,a,alpha in cases:
        err,pmf,mu,second=check(np.array(d),np.array(a),alpha)
        errs.append(err)
        print('edge',d,a,alpha,'pmf',pmf,'mean',mu,'variance',second-mu**2)
    # Mixing path-conditional PMFs is exact; variance must include between-path variation.
    for rep in range(100):
        err,pmf,mu,second=check(rng.random(4),rng.random(4),.5)
        mix.append((pmf,mu,second))
    mixed=np.mean([x[0] for x in mix],axis=0)
    mus=np.array([x[1] for x in mix]); seconds=np.array([x[2] for x in mix])
    n=np.arange(4);var=seconds.mean()-mus.mean()**2
    assert abs(mixed@n-mus.mean())<1.e-15
    assert abs(mixed@(n*n)-(mixed@n)**2-var)<1.e-15
    assert abs(var-(seconds-mus**2).mean()-mus.var())<1.e-15
    print('PASS random conditional paths',650,'deterministic edges',len(cases),'mixed paths',len(mix),'max numerical error',max(errs))
    print('Mixture variance',var,'mean conditional variance',(seconds-mus**2).mean(),'between-path variance',mus.var())

if __name__=='__main__':main()
