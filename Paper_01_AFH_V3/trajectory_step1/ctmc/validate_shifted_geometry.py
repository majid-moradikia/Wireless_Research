#!/usr/bin/env python3
"""Forward-only shift check: Markov boundary 5 μs before DATA start.
No waveform run, no Step 2 failure-kernel estimate. We check that the
centered FIR gate and payload overlap lie within a single [0,T] Markov
interval after moving the origin, and verify the exact law of the shifted
path geometry and sample alignment.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.integrate import quad
from ctmc_paths import *
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"review_gate/simulation/Paper_01_AFH/src"))
from afh.interference import transition
P=.1; SHIFT=GUARD_US; N=100000; SEED=73912

def interval_overlap(b,start=SHIFT,width=W_US):
    j=b.forward_jumps_us
    coeff=(1-2*b.start)*(-1.)**np.arange(j.shape[1])
    v=b.start*width+(np.maximum(start+width-j,0)-np.maximum(start-j,0))@coeff
    assert (v>=-1e-9).all() and (v<=width+1e-9).all()
    return np.clip(v/width,0,1)

def interval_sampled_overlap(b,start=SHIFT,width=W_US,fs=FS_MHZ):
    j=b.forward_jumps_us
    coeff=(1-2*b.start)*(-1.)**np.arange(j.shape[1])
    ticks=round(width*fs)
    n=np.clip(ticks-np.ceil((j-start)*fs),0,ticks)
    return np.clip(b.start+(n@coeff)/ticks,0,1)

def shifted_mask(b):
    # 0..570µs inclusive relative to boundary. Payload 5..565µs.
    return b.states(SAMPLE_TIMES_US+SHIFT)

def verify_translation():
    # Backward jump times negative from X(DATA start=0), forward positive.
    # Forward-only origin at -5µs, including genuine guard transitions and
    # multiple DATA-window jumps. Chronological right-continuity identical.
    orig=CTMCBatch(P,250.,0,np.array([[.125,100.,300.5,563.125,996.]]),
         np.array([[.375,2.,4.]]))
    j=np.sort(np.r_[-orig.backward_distances_us[0],orig.forward_jumps_us[0]])
    shifted=j[(j>=-SHIFT)&(j<=T_US-SHIFT)]+SHIFT
    y0=int(orig.states(np.array([-SHIFT]))[0,0])
    b=CTMCBatch(P,250.,y0,shifted[None,:],np.empty((1,0)),T_US,0.)
    np.testing.assert_array_equal(orig.states(),shifted_mask(b))
    np.testing.assert_allclose(orig.overlap(),interval_overlap(b),atol=1e-14,rtol=0)
    np.testing.assert_allclose(orig.lattice_overlap(),interval_sampled_overlap(b),atol=1e-14,rtol=0)
    assert b.end()[0]==orig.end(T_US-SHIFT)[0]
    assert b.end(SHIFT)[0]==orig.start
    print("Exact translated path parity: mask, continuous and sampled U, DATA start and shifted endpoint PASS.")

def main():
    verify_translation()
    rows=[];groups=[]
    for tau in (250.,2000.,8000.):
      Us=[]
      for x in (0,1):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,int(tau),x]))
        b=sample_batch(N,P,tau,x,rng,backward_us=0.)
        u=interval_overlap(b);v=interval_sampled_overlap(b)
        jD=((b.forward_jumps_us>=SHIFT)&(b.forward_jumps_us<=SHIFT+W_US)).sum(1)
        assert np.max(abs(u-v)-jD/DATA_TICKS)<2e-14
        small=CTMCBatch(P,tau,x,b.forward_jumps_us[:1024],np.empty((1024,0)),T_US,0.)
        mask=shifted_mask(small)
        assert mask.shape==(1024,4561) and np.all(mask[:,0]==x)
        np.testing.assert_allclose(mask[:,40:4520].mean(1),v[:1024],atol=1e-15,rtol=0)
        d0=b.end(SHIFT);y=b.end(T_US)
        expected=P+(x-P)*tau/W_US*(np.exp(-SHIFT/tau)-np.exp(-(SHIFT+W_US)/tau))
        Us.append(u.mean())
        st=[("DATA_start_ON",d0,transition(P,tau,SHIFT)[x,1],True),
            ("endpoint_ON",y,transition(P,tau,T_US)[x,1],True),
            ("shifted_U",u,expected,False)]
        for end in (0,1):
            ex=quad(lambda t:transition(P,tau,t)[x,1]*transition(P,tau,T_US-t)[1,end],
                    SHIFT,SHIFT+W_US,epsabs=1e-12,epsrel=1e-12)[0]/W_US
            st.append((f"shifted_joint_U_end{end}",u*(y==end),ex,False))
        for name,vals,ex,bern in st:
            se=np.sqrt(ex*(1-ex)/N) if bern else vals.std(ddof=1)/np.sqrt(N)
            z=(vals.mean()-ex)/se
            assert abs(z)<5.5,(tau,x,name,z)
            rows.append(dict(tau_us=tau,shifted_start=x,metric=name,n=N,observed=vals.mean(),expected=ex,se=se,z=z))
        groups.append(dict(tau_us=tau,shifted_start=x,n=N,continuous_U_mean=u.mean(),theory=expected,
            max_lattice_error=max(abs(u-v)),max_jumps_data=max(jD),data_start_ON=d0.mean(),endpoint_ON=y.mean()))
      mean=(1-P)*Us[0]+P*Us[1]
      print(f"tau={tau:g}us stationary-weighted shifted U mean {mean:.8g} expected {P:.8g}",flush=True)
    d=pd.DataFrame(rows);g=pd.DataFrame(groups)
    d.to_csv(HERE/"shifted_geometry_statistics.csv",index=False,float_format="%.17g")
    g.to_csv(HERE/"shifted_geometry_summary.csv",index=False,float_format="%.17g")
    print(g.to_string(index=False,float_format=lambda x:f"{x:.7g}"))
    print("Max |z| =",abs(d.z).max(),"across",len(d),"checks")
    print("PASS: forward-only shifted-boundary path geometry and law; no waveform rerun or conditional F estimate.")
if __name__=="__main__":main()
