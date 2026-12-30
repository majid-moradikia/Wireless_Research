#!/usr/bin/env python3
"""Independent finite summation and continuous CTMC diagnostics for the six-stratum law."""
import itertools as it
import numpy as np
from scipy.linalg import expm

p=.1; pi=np.array([1-p,p]); h=570.; gap=430.
def P(t,tau): return expm(np.array([[-p,p],[1-p,-(1-p)]])*t/tau)
def A(t,tau): return np.diag(np.exp(-np.array([p,1-p])*t/tau))
def zlabel(x,y,flags): return 2+2*x+y if any(flags) else x
def result(tau):
    # Exact law of state at midpoint and indicator of >=1 continuous jump
    # separately in each half of support. Markov atom vs dynamic transition.
    trans=[A(h/2,tau),P(h/2,tau)-A(h/2,tau)]
    fine=[[] for _ in range(6)]
    for x,m,y,a,b in it.product(range(2),repeat=5):
        w=trans[a][x,m]*trans[b][m,y]
        if w>0:
            z=zlabel(x,y,(a,b))
            fine[z].append((x,m,y,a,b,w))
    W=np.array([sum(f[-1] for f in ff) for ff in fine])
    theta=np.array([A(h,tau)[0,0],A(h,tau)[1,1],
                    (P(h,tau)-A(h,tau))[0,0],P(h,tau)[0,1],
                    P(h,tau)[1,0],(P(h,tau)-A(h,tau))[1,1]])
    np.testing.assert_allclose(W,theta,atol=2e-15)
    assert np.all(W>0)
    sx=np.array([0,1,0,0,1,1]); sy=np.array([0,1,0,1,0,1])
    joint=pi[sx,None]*W[:,None]*P(gap,tau)[sy[:,None],sx[None,:]]*W[None,:]
    np.testing.assert_allclose(joint.sum(),1.,atol=1e-15)
    # fixed-payload conditional rewards differ per slot and hidden path
    rng=np.random.default_rng(753)
    rr=[rng.uniform(0,1,(3,2,len(f))) for f in fine] # 3 blocks, 2 slots
    q=np.empty((3,2,6))
    for z,ff in enumerate(fine):
        q[:,:,z]=rr[z]@np.array([a[-1] for a in ff])/W[z]
    direct=np.zeros((3,6,6))
    for z,zp in it.product(range(6),repeat=2):
        for a,fa in enumerate(fine[z]):
            for b,fb in enumerate(fine[zp]):
                x,y=fa[0],fa[2]; xx=fb[0]
                direct[:,z,zp]+=pi[x]*fa[-1]*P(gap,tau)[y,xx]*fb[-1]*rr[z][:,0,a]*rr[zp][:,1,b]
    reduced=joint[None,:,:]*q[:,0,:,None]*q[:,1,None,:]
    np.testing.assert_allclose(direct,reduced,rtol=3e-14,atol=1e-17)
    fixed=direct.mean(0).sum()
    wrong=(joint*q[:,0].mean(0)[:,None]*q[:,1].mean(0)[None,:]).sum()
    print(f'tau={tau:g} fine rewards shared={fixed:.12f}, redraw_block={wrong:.12f}, abs error={abs(fixed-wrong):.6g}')
    assert abs(fixed-wrong)>1e-5
    # continuous dynamic diagonal includes hidden excursions even when endpoints
    # equal. A two-sample path proxy (only endpoints) would misclassify these.
    print('continuous-hidden diagonal weights',theta[[2,5]])
    # exact six-stratum matrix weight test with random q and explicit enumeration
    Q=q[:,0] # [b,z]
    F=[]
    for b in range(3):
        ff=np.zeros((2,2))
        for z in range(6):
            ff[sx[z]]+=W[z]*Q[b,z]*P(gap,tau)[sy[z]]
        F.append(ff)
    assert np.all(np.asarray(F)<=P(h+gap,tau)+1e-15)
    # independent exact continuous simulation (not calibration path sampler)
    def traverse(x,duration,rng):
        n=len(x); x=x.copy(); t=np.zeros(n); k=np.zeros(n,dtype=np.int32)
        live=np.arange(n)
        while len(live):
            r=np.where(x[live],1-p,p)/tau
            t[live]+=rng.exponential(1/r)
            live=live[t[live]<=duration]
            x[live]=1-x[live];k[live]+=1
        return x,k
    n=400_000
    x=(rng.random(n)<p).astype(np.int8)
    y,k=traverse(x,h,rng)
    z=np.where(k>0,2+2*x+y,x)
    xx,_=traverse(y,gap,rng)
    yy,kk=traverse(xx,h,rng)
    zz=np.where(kk>0,2+2*xx+yy,xx)
    v=np.bincount(z*6+zz,minlength=36).reshape(6,6)
    # avoid unreliable standardized deviations for rare cells
    keep=n*joint>=30
    standardized=(v-n*joint)/np.sqrt(n*joint*(1-joint))
    print('MC continuous support-pair n',n,'max |normal z| (E count >=30)',abs(standardized[keep]).max(),
          'zero expected<30 cells',np.count_nonzero(~keep))
    assert abs(standardized[keep]).max()<6
for tau in (250.,2000.,8000.): result(tau)
# Unbiased product requires independent residual slot replicas conditional on b.
# Bernoulli MLE Q with n=16, p=.2: E Q^2=p^2+p(1-p)/n. Exact check.
from scipy.stats import binom
n=16; q=np.arange(n+1)/n; prob=binom.pmf(np.arange(n+1),n,.2)
np.testing.assert_allclose((q@prob)**2,.2**2,atol=1e-15)
np.testing.assert_allclose((q*q)@prob,.2**2+.2*.8/n,atol=1e-15)
print('independent Q product unbiased (.04); reuse same Q upward to .05')
print('ALL CHECKS PASS')
