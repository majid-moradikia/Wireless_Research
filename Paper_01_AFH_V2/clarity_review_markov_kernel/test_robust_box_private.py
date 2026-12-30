"""Private illustrative p/tau box diagnostic; not claimed calibrated uncertainty."""
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import quad_vec
from verify_occupancy_kernel import occupancy_density, transition
from test_uncertainty_nominal import radio
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'analytic_kernel_inputs'/'correlation_investigation'))
from investigate_correlation import horizon
w=.56; T=1.
# Known knots where the linear-in-logodds source LUT changes slope.
grid=radio.data_table.sinr_db.to_numpy()
with np.errstate(divide='ignore', invalid='ignore'):
    roots=(radio.data[:,None]/10**(grid[None,:]/10)-radio.ne)/radio.ext_e[:,None]
knots=np.unique(roots[(roots>0)&(roots<1)&np.isfinite(roots)])

def d(u):
    return radio.lookup(10*np.log10(radio.data/(radio.ne+radio.ext_e*u)),'DATA')

def kernel(p,tau):
    a,b=p*w/tau,(1-p)*w/tau
    c,_=quad_vec(lambda x:d(x)[:,None,None]*occupancy_density(x,a,b)[None,:,:],0.,1.,
                 epsabs=1e-12,epsrel=1e-12,points=knots)
    c[:,0,0]+=d(0.)*np.exp(-a)
    c[:,1,1]+=d(1.)*np.exp(-b)
    return c@transition(p,tau,T-w)
cases=[(57344,tuple(range(37))),(57344,tuple(k for k in range(37) if k!=1)),(15567,tuple(range(37)))]
hops=[horizon(ch,start=n,events=50) for n,ch in cases]
def risks(p,tau):
    K=kernel(p,tau); rv=[]
    for h in hops:
        v=np.broadcast_to([1-p,p],(len(h),2)).copy()
        for s in range(h.shape[1]): v=np.einsum('...i,...ij->...j',v,K[h[:,s]])
        rv.append(np.mean(v.sum(axis=1))*1e6)
    return np.array(rv)
def dominant(p_high,a,b):
    alpha=p_high/a; beta=(1-p_high)/b
    return risks(alpha/(alpha+beta),1./(alpha+beta))
if __name__=='__main__':
    p_high=.11; p_low=.09
    ts=np.linspace(1.8,2.2,5)
    lower=np.max([risks(p_high,t) for t in ts],axis=0)
    upper=np.max([dominant(p_high,a,b) for a,b in zip(ts[:-1],ts[1:])],axis=0)
    coarse=dominant(p_high,ts[0],ts[-1])
    nom=risks(.1,2.)
    print('ILLUSTRATIVE UNCERTAINTY BOX, not estimated',f'p=[{p_low},{p_high}], tau=[{ts[0]},{ts[-1]}]')
    for i,(n,ch) in enumerate(cases):
        print('start',n,'K',len(ch),'nominal',nom[i],'grid lower',lower[i],'certified upper 4 cells',upper[i],'single domination upper',coarse[i])
        assert upper[i]>=lower[i] and coarse[i]>=upper[i]
    print('PASS')
