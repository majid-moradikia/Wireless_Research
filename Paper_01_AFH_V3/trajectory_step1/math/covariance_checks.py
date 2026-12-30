#!/usr/bin/env python3
"""Independent checks of finite-grid trajectory-conditioned boundary Gaussian law.

No import from trajectory_step1 waveform implementation; separate filter
construction and independent covariance/linear projection implementations.
Uses frozen GFSK TX for a separate full-packet decision-law sanity check.
"""
from pathlib import Path
import sys, json, math
import numpy as np
from scipy.signal import firwin, fftconvolve
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.linalg import cholesky_banded
from scipy.stats import beta
from scipy.special import expit
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/"review_gate/wireless/legacy_evidence"))
import paper01_gfsk as modem
rng=np.random.default_rng(20261231)
FS=8e6; B=1e6; SPS=8; M=40; WIDTH=81; BAND=10; G=modem.GUARD
# Independent receiver-filter constructor, including DC gain and ENBW.
make_filter=lambda c:firwin(WIDTH,c,fs=FS,window=("kaiser",7.0))
cutoff=brentq(lambda c: FS*np.dot(make_filter(c),make_filter(c))-B,.35e6,.75e6)
h=make_filter(cutoff); row=h[::-1].copy(); norm=FS/B
np.testing.assert_allclose(h,modem.receive_filter(),atol=3e-15,rtol=2e-13)
assert abs(h.sum()-1)<1e-13 and abs(norm*np.dot(h,h)-1)<1e-12
def stdc(shape):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2.)
def densephi(L):
    # First input index corresponds t0-40/Fs; row j support is j*SPS .. j*SPS+80.
    n=L*SPS+2*M+1
    ix=(SPS*np.arange(L+1)[:,None]+np.arange(WIDTH)[None,:]).ravel()
    jj=np.repeat(np.arange(L+1),WIDTH)
    return csr_matrix((np.tile(row,L+1),(jj,ix)),shape=(L+1,n))
def explicit_cov(phi,v):
    return norm*(phi.multiply(v[None,:])@phi.T).toarray()
def band_cov(L,v):
    # Alternate direct overlap sum; SciPy lower-band convention A_band[d,j]=A[j+d,j].
    n=L+1
    windows=np.lib.stride_tricks.sliding_window_view(v,WIDTH)[::SPS]
    ab=np.zeros((min(BAND,L)+1,n))
    for lag in range(len(ab)):
        offset=lag*SPS
        weight=row[:WIDTH-offset]*row[offset:]
        ab[lag,:n-lag]=norm*(windows[lag:,:WIDTH-offset]@weight)
    return ab
def band_dense(ab,symmetric):
    n=ab.shape[1]; a=np.zeros((n,n))
    for lag in range(len(ab)):
        j=np.arange(n-lag)
        a[j+lag,j]=ab[lag,:n-lag]
        if symmetric and lag:a[j,j+lag]=ab[lag,:n-lag]
    return a
def draw_project(phi,v,n):
    z=stdc((n,phi.shape[1]))*np.sqrt(norm*v)[None,:]
    return (phi@z.T).T
def draw_band(lb,n):
    D=stdc((n,lb.shape[1])); Z=np.zeros_like(D)
    for lag in range(lb.shape[0]):
        Z[:,lag:]+=D[:,:D.shape[1]-lag]*lb[lag,:D.shape[1]-lag]
    return Z
def estimated_cov(z):
    return z.T@z.conj()/len(z)
def estimated_pseudo(z):
    return z.T@z/len(z)
def errscale(c,n):
    v=np.diag(c)
    return np.sqrt(np.outer(v,v)/n)
# 1. Structural tests for low and full dimensions, several exact-gate patterns.
struct=[]
for L in [12,560]:
    phi=densephi(L); n=phi.shape[1]
    t=np.arange(n)-M
    xsets={"off":np.zeros(n),"on":np.ones(n),"front":(t<.2*L*SPS).astype(float),
           "middle":((t>.27*L*SPS)&(t<=.63*L*SPS)).astype(float),
           "multi_toggle":((t%113)<47).astype(float)}
    for name,x in xsets.items():
        v=.01+.06*x
        c=explicit_cov(phi,v)
        ab=band_cov(L,v); c2=band_dense(ab,True)
        lb=cholesky_banded(ab,lower=True)
        l=band_dense(lb,False); c3=l@l.T
        e1=float(np.max(abs(c-c2)));e2=float(np.max(abs(c-c3)))
        assert e1<1e-13 and e2<1e-13
        assert np.all(np.diag(lb[0:1])>0) # first pivot; full diagonal checked below
        assert np.all(lb[0]>0)
        i,j=np.indices(c.shape)
        assert np.max(abs(c[abs(i-j)>BAND]),initial=0.)<1e-15
        if name in ("on","off"):
            np.testing.assert_allclose(np.diag(c),v[0],atol=1e-14)
        # Compare exactly same prefilter white-noise samples against true same-convolution.
        z=stdc((5,n))*np.sqrt(norm*v)[None,:]
        via_sparse=(phi@z.T).T
        via_filter=fftconvolve(z,h[None,:],mode="same",axes=1)[:,M+SPS*np.arange(L+1)]
        e3=float(np.max(abs(via_sparse-via_filter)))
        assert e3<1e-13
        struct.append((L,name,e1,e2,e3,float(c[0,1]/np.sqrt(c[0,0]*c[1,1]))))
print("Structural max error overlap-vs-sparse, Cholesky-factor reconstruct, direct FIR vs projected:",
      *(max(r[i] for r in struct) for i in [2,3,4]))
print("Representative stationary boundary correlation by symbol lag (normalized):")
q=explicit_cov(densephi(12),np.ones(12*SPS+81))
for l in range(11):print(l,float(q[l,0]))
print("Full L=560 support input 4561 samples, Gaussian boundary dimension 561, half-bandwidth 10.")
# 2. Independent low-dimensional conditional draws: covariance and pseudo-covariance.
L=12;phi=densephi(L);K=phi.shape[1];t=np.arange(K)-M
x=((t>18)&(t<75)).astype(float); v=.01+.06*x
C=explicit_cov(phi,v); lb=cholesky_banded(band_cov(L,v),lower=True)
N=40000
for name,draw in (("direct_white_projection",lambda:draw_project(phi,v,N)),("exact_banded_compression",lambda:draw_band(lb,N))):
    z=draw(); er=estimated_cov(z)-C; ps=estimated_pseudo(z)
    se=errscale(C,N)
    zcov=np.max(abs(er)/se); zps=np.max(abs(ps)/se)
    rel=np.max(abs(er))/np.max(np.diag(C))
    mean=np.max(abs(z.mean(0))/np.sqrt(np.diag(C)/N))
    print(f"{name}, n={N}: max covariance abs error {np.max(abs(er)):.7g}; relative to max variance {rel:.5g}; max |error|/complex SE {zcov:.3f}; max pseudocov |.|/SE {zps:.3f}; mean normalized {mean:.3f}")
    # sanity only, not simultaneous formal coverage test
    assert zcov<6 and zps<7 and mean<6
# 3. Independent low-dimensional decision-event check: shared boundary itself
# induces correlated adjacent decisions even if C diagonal. Here all fixed noiseless
# boundary phases increase by pi/2 (all bits 1), unit signal, moderate iid noise.
N=150000
mu=np.exp(1j*np.pi/2*np.arange(3)); z=mu+np.sqrt(.6)*stdc((N,3))
bad=np.imag(z[:,1:]*z[:,:-1].conj())<=0
p0,p1=bad.mean(0);joint=np.mean(bad[:,0]&bad[:,1])
cov=joint-p0*p1
print(f"iid boundary noise counterexample: P(bit error0)={p0:.6g}, P(bit error1)={p1:.6g}, joint={joint:.6g}, product={p0*p1:.6g}, covariance={cov:.6g}")
assert abs(cov)>.001
# 4. Full packet decision test under finite-grid CTMC gate + controlled reference
# signal-to-noise ratio. The gate is a fixed hypothetical path, not random trials.
L=560;phi=densephi(L);t=np.arange(phi.shape[1])-M
# Real nominal two-path channel 29 desired coefficients; use controlled disturbance
# power to avoid degeneracy; no claim of frozen full link replay.
fc=2464.;rho=.78;tau_d=70e-9;phase=.8-2*np.pi*(fc-2440.)*1e6*tau_d
a=1/np.sqrt(1+rho*rho);b=rho*np.exp(1j*phase)*a
center=abs(a+b)**2; nv=center/10**(14./10); jv=.7*nv
x=((t>=int(.18*L*SPS))&(t<int(.63*L*SPS))).astype(float)
v=nv+jv*x
lb=cholesky_banded(band_cov(L,v),lower=True)
l=np.arange(-24,25);dt=np.sinc(l-tau_d*FS)*np.kaiser(len(l),8.6);dt/=dt.sum()
fd=np.linspace(-1e6,1e6,101);he=np.exp(-2j*np.pi*fd[:,None]*l[None,:]/FS)@dt
print("Fractional-delay max complex response error at ±1 MHz",np.max(abs(he-np.exp(-2j*np.pi*fd*tau_d))))
N=1024;BATCH=32;raw=[];cmp=[];discord=[]
for i in range(0,N,BATCH):
    n=min(N-i,BATCH)
    bits=rng.integers(0,2,(n,2*G+L),dtype=np.uint8)
    sig,_=modem.transmit(bits); sig=modem.filt(sig,h)
    delayed=fftconvolve(sig,dt[None,:],mode="same",axes=1)
    sig=a*modem.boundary_samples(sig,L)+b*modem.boundary_samples(delayed,L)
    E=[]
    for noi in (draw_project(phi,v,n),draw_band(lb,n)):
        z=sig+noi
        original=modem.detect(z)
        sign=np.imag(z[:,1:]*z[:,:-1].conj())>0
        np.testing.assert_array_equal(original,sign)
        E.append(np.any(sign!=bits[:,G:G+L],axis=1))
    raw.extend(E[0]);cmp.extend(E[1])
raw=np.array(raw);cmp=np.array(cmp)
difference=(raw.astype(float)-cmp.astype(float))
se=difference.std(ddof=1)/np.sqrt(N)
# Separate estimators share input block bits but independent boundary noise draws;
# paired difference confidence by discordant probabilities (conservative union).
nw=int(np.sum(raw&~cmp));nb=int(np.sum(cmp&~raw))
def cp(e,n,a=.05):
    return (0 if e==0 else beta.ppf(a/2,e,n-e+1),1 if e==n else beta.ppf(1-a/2,e+1,n-e))
lw,uw=cp(nw,N,.025);lb,ub=cp(nb,N,.025)
print(f"Full 560-bit two-path controlled-path check n={N}: projected {raw.sum()} errors qhat={raw.mean():.6g} CI={cp(raw.sum(),N)}; compressed {cmp.sum()} errors qhat={cmp.mean():.6g} CI={cp(cmp.sum(),N)}")
print(f"Paired difference {difference.mean():.6g}, paired SE {se:.6g}, conservative 95% difference interval [{lw-ub:.6g},{uw-lb:.6g}], discordances {nw}/{nb}.")
assert abs(difference.mean())<=4.5*se and lw-ub<=0<=uw-lb
# 5. Exact sampled-chain guard / continuous jump distinction. Continuous first and
# last observed sample are separated by 4560 increments of .125 microseconds.
# Difference between at least one continuous jump and a sampled state change is
# small here, but paths at sub-grid positions are not equivalent to true RF. 
p=.1; duration_us=570.; samp_us=1e6/FS
for tau_us in [250.,2000.,8000.]:
    pi=np.array([1-p,p]);dt=samp_us
    a=p/tau_us;b=(1-p)/tau_us
    rho=-np.expm1(-dt/tau_us)
    P=np.array([[1-p*rho,p*rho],[(1-p)*rho,1-(1-p)*rho]])
    n_steps=int(round(duration_us/dt))
    assert n_steps==4560
    exactfull=np.array([[1-p*(1-np.exp(-duration_us/tau_us)),p*(1-np.exp(-duration_us/tau_us))],
                         [(1-p)*(1-np.exp(-duration_us/tau_us)),1-(1-p)*(1-np.exp(-duration_us/tau_us))]])
    assert np.max(abs(np.linalg.matrix_power(P,n_steps)-exactfull))<1e-11
    continuous=1-pi@np.exp(-np.array([a,b])*duration_us)
    sampled=1-pi@np.diag(P)**n_steps
    assert continuous+1e-14>=sampled
    exp_jumps=2*p*(1-p)*duration_us/tau_us
    print(f"tau_us={tau_us:g}: P(any true jump)={continuous:.9g}, P(any sampled change)={sampled:.9g}, difference={continuous-sampled:.3g}, expected true jumps={exp_jumps:.8g}")
print("PASS all independent covariance, projection, compressed conditional-sampling, decision-sign and exact-grid transition sanity checks.")
