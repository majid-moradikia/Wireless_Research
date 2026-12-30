"""Private diagnostic only: confidence bounds with source PHY calibration and bridge generator.
This is not part of the original paper's experiment; all interval methods considered separately."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
root=Path(__file__).parent
sys.path.insert(0,str(root/'actual_ref'))
import phy,interference
from verify_occupancy_kernel import weighted_kernel
cfg=json.loads((root/'actual_ref'/'pilot.json').read_text())
radio=phy.Radio(cfg,root/'actual_ref')
p=.1; tau=2.; T=1.; w=.56; M=37; C=4*M; delta=.05
P=interference.transition(p,tau,T)
pi=np.array([1-p,p]); ends=np.arange(2)
Aprob=np.array([np.exp(-p*w/tau),np.exp(-(1-p)*w/tau)])[:,None]*interference.transition(p,tau,T-w)/P
l=radio.lookup(10*np.log10(radio.data/radio.ne),'DATA')
u=radio.lookup(10*np.log10(radio.data/(radio.ne+radio.ext_e)),'DATA')
R=u-l

def d(k,x):
    return radio.lookup(10*np.log10(radio.data[k]/(radio.ne+radio.ext_e[k]*x)),'DATA')

def kl(x,y):
    return xlogy(x,x/y)+xlogy(1-x,(1-x)/(1-y))

def klci(vals,low,up):
    if up==low:return low,up
    n=len(vals)
    if not n:return low,up
    x=np.clip((np.mean(vals)-low)/(up-low),0,1)
    h=np.log(2*C/delta)/n
    if x<=0:return low,low+(up-low)*(-np.expm1(-h))
    if x>=1:return low+(up-low)*np.exp(-h),up
    eps=1e-14
    a=brentq(lambda y: kl(x,y)-h,eps,x,xtol=1e-15) if kl(x,eps)>h else 0.
    b=brentq(lambda y: kl(x,y)-h,x,1-eps,xtol=1e-15) if kl(x,1-eps)>h else 1.
    return low+(up-low)*a,low+(up-low)*b

def build(N,seed):
    cfg['kernel_calibration']['paths_per_enabled_source_per_positive_boundary_state_pair']=N
    X,_=interference.bridges(cfg,'external',seed)
    h=np.log(2*C/delta); eH=np.sqrt(h/(2*N)); eDKW=np.sqrt(np.log(8/delta)/(2*N))
    F=np.empty((M,2,2)); out={}
    for method in ['Hoeffding','DKW','KL','atom-KL']:
        out[method]=(np.zeros_like(F),np.zeros_like(F))
    for (x,y),wds in X.items():
        vals=wds[:,0]
        for k in range(M):
            ds=d(k,vals); m=ds.mean();F[k,x,y]=P[x,y]*m
            for key,e in [('Hoeffding',eH),('DKW',eDKW)]:
                lo=max(l[k],m-R[k]*e);hi=min(u[k],m+R[k]*e)
                out[key][0][k,x,y]=P[x,y]*lo
                out[key][1][k,x,y]=P[x,y]*hi
            lo,hi=klci(ds,l[k],u[k]);out['KL'][0][k,x,y]=P[x,y]*lo;out['KL'][1][k,x,y]=P[x,y]*hi
            atom=d(k,x); A=Aprob[x,y]
            lo,hi=klci(ds[vals!=x],l[k],u[k])
            out['atom-KL'][0][k,x,y]=P[x,y]*(A*atom+(1-A)*lo)
            out['atom-KL'][1][k,x,y]=P[x,y]*(A*atom+(1-A)*hi)
    return F,out

def risk(F,h):
    v=pi
    for k in h:v=v@F[k]
    return v.sum()

if __name__=='__main__':
    true=np.array([weighted_kernel(p,tau,w,T,lambda x:d(k,x))[0] for k in range(M)])
    for N in [512,2048,8192]:
        F,ci=build(N,2001)
        print(f"N={N}, seed=2001, fixed-model nominal d_k")
        for method,(a,b) in ci.items():
            print(method,"all 148 entries covered",((a<=true+1e-13)&(b>=true-1e-13)).all())
        for seq in [[6,29,5,29],[6,28,5,28],[3,14,2,14]]:
            print("SEQ",seq,"risk ppm exact",risk(true,seq)*1e6,"MC",risk(F,seq)*1e6)
            for method,(a,b) in ci.items():print(method, np.round([risk(a,seq)*1e6,risk(b,seq)*1e6],5))
