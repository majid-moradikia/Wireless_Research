"""Independent reviewer calculations; does not import manuscript authors' kernels."""
from pathlib import Path
import numpy as np
from itertools import product
from scipy.stats import beta
from scipy.linalg import expm
from scipy.special import iv
from scipy.integrate import quad_vec
rng=np.random.default_rng(39028765)
ROOT=Path(__file__).resolve().parents[2]
def P(p,tau,t):
 pi=np.array([1-p,p]); return np.ones((2,1))*pi+np.exp(-t/tau)*(np.eye(2)-np.ones((2,1))*pi)
p=.1;tau=8;pi=np.array([.9,.1]);W=.570;delta=.430;gap=10-(3+W);T=P(p,tau,10);one=np.ones(2)
# Exhaustive event patterns, alternative count/run/covariance moments and audio conditioning.
maxerr=0.; sign=set()
for trial in range(80):
 N=7; L=rng.random((N,2,2))*T; J=T-L
 seq=list(product([0,1],repeat=N)); probs=[]
 for x in seq:
  v=pi.copy()
  for i,a in enumerate(x):v=v@(L[i] if a else J[i])
  probs.append(v@one)
 probs=np.asarray(probs); X=np.asarray(seq); assert abs(probs.sum()-1)<2e-15
 marginal=np.einsum('i,nij,j->n',pi,L,one)
 exact_m=(probs[:,None]*X).sum(0)
 maxerr=max(maxerr,np.max(np.abs(marginal-exact_m)))
 for i in range(N):
  for j in range(i+1,N):
   c=pi@L[i]@np.linalg.matrix_power(T,j-i-1)@L[j]@one
   cov=c-marginal[i]*marginal[j]
   sign.add(np.sign(cov))
   maxerr=max(maxerr,abs(c-probs@(X[:,i]*X[:,j])))
 # loss count via marked products, run first hits
 counts=X.sum(1); cnt=np.zeros((N+1,2));cnt[0]=pi
 for i in range(N):cnt=cnt@J[i]+np.vstack([np.zeros((1,2)),cnt[:-1]@L[i]])
 maxerr=max(maxerr,np.max(np.abs(cnt@one-np.bincount(counts,weights=probs,minlength=N+1))))
 for b in range(1,N+2):
  w=np.zeros((b,2));w[0]=pi;hit=0.
  for i in range(N):
   hit+=(w[-1]@L[i])@one
   w=np.vstack([w.sum(0)@J[i],w[:-1]@L[i]])
  true=sum(v for x,v in zip(seq,probs) if any(all(x[i:i+b]) for i in range(N-b+1)))
  maxerr=max(maxerr,abs(hit-true))
 # exact two-disjoint pattern terms + residual conditioner independent distribution
 V=np.zeros((N+1,3,2));V[:,0]=1
 for i in range(N-1,-1,-1):
  for k in range(1,3):V[i,k]=J[i]@V[i+1,k]+L[i]@V[i+1,k-1]
 M2=pi@V[0,2];maxerr=max(maxerr,abs(M2-probs[counts>=2].sum()))
 suffix=np.ones((N+1,2));prefix=np.zeros((N+1,2));prefix[0]=pi
 for i in range(N):prefix[i+1]=prefix[i]@J[i]
 for i in range(N-1,-1,-1):suffix[i]=J[i]@suffix[i+1]
 for i in range(N):
  e=np.zeros(N,int);e[i]=1;mask=(X==e).all(1)
  maxerr=max(maxerr,abs(prefix[i]@L[i]@suffix[i+1]-probs[mask][0]))
  if i<N-1:
   e[i+1]=1;mask=(X==e).all(1)
   maxerr=max(maxerr,abs(prefix[i]@L[i]@L[i+1]@suffix[i+2]-probs[mask][0]))
assert maxerr<1e-12 and sign=={-1,1},(maxerr,sign)
print('80 independent sequence enumerations: max abs discrepancy',maxerr,'both covariance signs',sign)
# Actual 208-event kernel results, positive accumulation independent from builder DPs.
Z=np.load(ROOT/'v4_recovery/audio/audio_event_kernels.npz');L=Z['L'];J=T-L
assert L.min()>-1e-15 and J.min()>-1e-15
for name,l,j in zip(Z['policies'],L,J):
 nwin=len(l);v0=np.broadcast_to(pi,(nwin,2)).copy();v1=np.zeros_like(v0);hit1=np.zeros(nwin);hit2=np.zeros(nwin);w0=v0.copy();w1=v1.copy()
 for k in range(l.shape[1]):
  hit1+=np.einsum('bi,bij->b',v0,l[:,k]);hit2+=np.einsum('bi,bij->b',w1,l[:,k])
  v1=np.einsum('bi,bij->bj',v1,j[:,k])+np.einsum('bi,bij->bj',v0,l[:,k])
  v0=np.einsum('bi,bij->bj',v0,j[:,k])
  w0,w1=np.einsum('bi,bij->bj',w0+w1,j[:,k]),np.einsum('bi,bij->bj',w0,l[:,k])
 p2=(1-(v0+v1).sum(1)).mean()
 print('actual',name,'P(any)',hit1.mean(),'P(count>=2)',p2,'P(run>=2)',hit2.mean())
# Occupation integral compared to Feynman-Kac at nontrivial weights.
err=0.
for a,c,kappa in [(0.5,0.3,-2),(0.1,0.9,1.5),(5.,.8,2),(.003,.0002,-1),(10,8,.9)]:
 Q=np.array([[-a,a],[c,-c]])
 def f(u):
  z=a*c*u*(1-u);E=np.exp(-a*(1-u)-c*u+kappa*u);q=iv(1,2*np.sqrt(z))/np.sqrt(z) if z>0 else 1
  return E*np.array([[a*c*(1-u)*q,a*iv(0,2*np.sqrt(z))],[c*iv(0,2*np.sqrt(z)),a*c*u*q]])
 m=quad_vec(f,0,1,epsabs=1e-11)[0]+np.diag([np.exp(-a),np.exp(-c+kappa)])
 err=max(err,np.max(abs(m-expm(Q+np.diag([0,kappa])))))
assert err<1e-12
print('occupation/Feynman-Kac max abs discrepancy',err)
# Non-monotone sample gate reward, enumerate path weights with interval bounds.
n=5;ps=[.05,.15];ts=[1.,4.];dt=.125
paths=np.asarray(list(product(range(2),repeat=n+1)),int)
q=rng.uniform(size=len(paths));lo=[];hi=[]
corners=np.array([P(pp,tt,dt) for pp in ps for tt in ts]);plo=corners.min(0);phi=corners.max(0)
def weighted(M,p0):
 w=p0[paths[:,0]].copy()
 for i in range(n):w*=M[paths[:,i],paths[:,i+1]]
 return w@q
lower=weighted(plo,np.array([1-ps[1],ps[0]]));upper=weighted(phi,np.array([1-ps[0],ps[1]]))
for p_ in np.linspace(*ps,31):
 for tau_ in np.linspace(*ts,31):
  r=weighted(P(p_,tau_,dt),np.array([1-p_,p_]))
  assert lower-1e-14<=r<=upper+1e-14
print('nonmonotone path box checks 961 points, envelope',lower,upper)
# Independent four-state feedback algebra and marked-PGF/reward comparison via explicit outcome recursion.
p2=.3;tz=3;Tz=np.kron(P(p,tau,1),P(p2,tz,1));pz=np.kron(pi,[.7,.3]);g=np.ones(4)
for trial in range(30):
 # Five admissible branches whose sum is P_Z. Recognition independence enforced via independent products.
 n=4; K=[]; branches=[]
 for s in range(n):
  dgap=np.kron(P(p,tau,.71),P(p2,tz,.71));agap=np.kron(P(p,tau,.29),P(p2,tz,.29))
  Df=rng.uniform(size=(4,4))*dgap;Ds=dgap-Df
  Af=rng.uniform(size=(4,4))*agap;As=agap-Af;A0=Af+As;al=rng.uniform()
  F0=(1-al)*Df@A0;Ff=al*Df@Af;Fs=al*Df@As;Sf=Ds@Af;Ss=Ds@As
  branches.append((F0,Ff,Fs,Sf,Ss))
  M=np.zeros((12,12));M[:4,:4]=F0+Ff+Fs;M[:4,4:8]=Sf;M[:4,8:]=Ss;M[4:8,4:8]=F0+Ff+Sf;M[4:8,8:]=Fs+Ss;M[8:,8:]=Tz;K.append(M)
  assert np.max(abs(M.sum(1)-1))<1e-12
 # state recursion plus counts explicit per branch
 d={(0,0,0,0):pz.copy()};u=np.r_[pz,np.zeros(8)];Tsum=Dsum=Asum=0.
 for s,M in enumerate(K):
  F0,Ff,Fs,Sf,Ss=branches[s]
  Tsum+=u[:8].sum();Dsum+=u[4:8].sum()
  Asum+=(u[:4]+u[4:8])@(Ff+Fs+Sf+Ss)@g
  u=u@M
  nxt={}
  for (state,t,v,a),row in d.items():
   if state==0: B=[(0,1,0,0,F0),(0,1,0,1,Ff),(0,1,0,1,Fs),(1,1,0,1,Sf),(2,1,0,1,Ss)]
   elif state==1:B=[(1,1,1,0,F0),(1,1,1,1,Ff),(2,1,1,1,Fs),(1,1,1,1,Sf),(2,1,1,1,Ss)]
   else:B=[(2,0,0,0,Tz)]
   for z,dt,dv,da,F in B:
    key=z,t+dt,v+dv,a+da;nxt[key]=nxt.get(key,np.zeros(4))+row@F
  d=nxt
 stats=np.zeros(3);end=np.zeros(3)
 for (z,t,v,a),row in d.items():stats+=np.array([t,v,a])*row.sum();end[z]+=row.sum()
 assert np.max(abs(stats-[Tsum,Dsum,Asum]))<1e-12
 assert np.max(abs(end-u.reshape(3,4).sum(1)))<1e-12
print('30 independent feedback reward/count enumeration cases: PASS')
u=beta.ppf(.95,np.arange(1,5),64000-np.arange(4))*1e6
assert u[2]<=100<u[3]
print('exact CP upper bound ppm for Z=0..3:',u)
print('PASS')
