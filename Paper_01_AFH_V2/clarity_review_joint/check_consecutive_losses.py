"""Private synthetic verification: exact event loss moments and bursts, deterministic schedule only."""
import numpy as np, sys
from itertools import product
from pathlib import Path
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'clarity_review_markov_kernel'))
from verify_occupancy_kernel import weighted_kernel,transition

def events(p,tau,schedule,w=.56,Tse=1.,Tiso=10.):
    # Three synthetic PER functions; no actual campaign result.
    ds=[lambda u:expit(-2+5*u),lambda u:expit(-1+4*u),lambda u:expit(-3+6*u)]
    F=np.array([weighted_kernel(p,tau,w,Tse,d)[0] for d in ds])
    out=[]; S=len(schedule[0])
    P=transition(p,tau,Tiso);idle=transition(p,tau,Tiso-S*Tse)
    for hops in schedule:
        M=np.eye(2)
        for k in hops:M=M@F[k]
        out.append(M@idle)
    M=np.array(out); B=P[None,:,:]-M
    assert np.min(B)>=-1e-13
    return M,B,P,np.array([1-p,p])

def moment_dp(A,C,v):
    # row-vector transition A with unit-reward subkernel C
    m=np.zeros_like(v); w=m.copy()
    for aa,cc in zip(A,C):
        w=w@aa+2*m@cc+v@cc
        m=m@aa+v@cc
        v=v@aa
    E=m.sum();V=w.sum()-E**2
    return E,V

def enumerate_event_paths(M,B,pi):
    states=[];probs=[]
    for flags in product((0,1),repeat=len(M)):
        row=pi.copy()
        for n,L in enumerate(flags):row=row@(M[n] if L else B[n])
        states.append(flags);probs.append(row.sum())
    return np.array(states),np.array(probs)

def burst_automaton(M,B,pi,ell):
    v=np.zeros((ell,2));v[0]=pi
    hit=0.
    for m,b in zip(M,B):
        next_=np.zeros_like(v)
        next_[0]=v.sum(axis=0)@b
        for j in range(ell-1):next_[j+1]=v[j]@m
        hit+=(v[-1]@m).sum()
        v=next_
    return hit

def occurrence_lift(M,B,pi,ell):
    A=[];C=[]
    for m,b in zip(M,B):
        aa=np.zeros((2*ell,2*ell));cc=aa.copy()
        for j in range(ell):
            aa[2*j:2*j+2,:2]+=b
            k=min(j+1,ell-1)
            aa[2*j:2*j+2,2*k:2*k+2]+=m
            if j==ell-1:cc[2*j:2*j+2,2*k:2*k+2]+=m
        A.append(aa);C.append(cc)
    v=np.zeros(2*ell);v[:2]=pi
    return moment_dp(A,C,v)

def expected_maximal_runs(M,B,pi,ell):
    H=len(M);s=0.
    for n in range(H-ell+1):
        row=pi.copy()
        if n>0:row=row@B[n-1]
        for k in range(n,n+ell):row=row@M[k]
        if n+ell<H:row=row@B[n+ell]
        s+=row.sum()
    return s

def maxrun(vals):
    chunks=[];n=0
    for x in (*vals,0):
        if x:n+=1
        elif n:chunks.append(n);n=0
    return chunks

def main():
    rng=np.random.default_rng(20261229);err=0.;mincov=1.
    for rep in range(16):
        H=7; p=.1 if rep%2 else .45; tau=[.25,2.,8.][rep%3]
        schedule=rng.integers(0,3,size=(H,4))
        M,B,P,pi=events(p,tau,schedule)
        seq,pr=enumerate_event_paths(M,B,pi); assert abs(pr.sum()-1)<1e-12
        cnt=seq.sum(axis=1);E=pr@cnt; V=pr@(cnt**2)-E*E
        em,vm=moment_dp([P]*H,M,pi)
        err=max(err,abs(E-em),abs(V-vm))
        q=pi@M@np.ones(2)
        qvar=np.sum(q*(1-q));assert V>=qvar-1e-13
        for n in range(H):
            for m in range(n+1,H):
                pair=pi@M[n]@np.linalg.matrix_power(P,m-n-1)@M[m]@np.ones(2)
                enum=pr@(seq[:,n]*seq[:,m]);err=max(err,abs(pair-enum))
                cov=pair-q[n]*q[m]; mincov=min(mincov,cov)
                v=np.array([-np.sqrt(p/(1-p)),np.sqrt((1-p)/p)])
                exact_cov=np.exp(-(m-n-1)*10/tau)*(pi@M[n]@v)*(v@np.diag(pi)@M[m]@np.ones(2))
                err=max(err,abs(exact_cov-cov));assert cov>=-1e-12
        for ell in range(1,H+2):
            counts=np.array([sum(np.all(x[j:j+ell]) for j in range(H-ell+1)) for x in seq])
            E1=pr@counts; V1=pr@(counts**2)-E1**2
            h1=pr@(counts>0);h2=burst_automaton(M,B,pi,ell)
            e2,v2=occurrence_lift(M,B,pi,ell)
            run_ct=np.array([maxrun(x).count(ell) for x in seq])
            err=max(err,abs(h1-h2),abs(E1-e2),abs(V1-v2),
                    abs(pr@run_ct-expected_maximal_runs(M,B,pi,ell)))
            for n in range(H-ell+1):
                qrun=pi.copy()
                for s in range(n,n+ell):qrun=qrun@M[s]
                run=qrun.sum();enum=pr@np.prod(seq[:,n:n+ell],axis=1)
                err=max(err,abs(run-enum));assert run>=np.prod(q[n:n+ell])-1e-13
        if rep==2:
            print('Example synthetic tau',tau,'p',p,'H',H,'mean',E,'variance',V,'IID unequal-marginal variance',qvar)
            print('P(any adjacent 2-loss window)',burst_automaton(M,B,pi,2))
    assert err<1e-12
    print('PASS 16 random deterministic schedules, full 2^7 loss-pattern enumeration, lengths 1 through 8; max absolute numerical error',err,'min covariance',mincov)
if __name__=='__main__': main()
