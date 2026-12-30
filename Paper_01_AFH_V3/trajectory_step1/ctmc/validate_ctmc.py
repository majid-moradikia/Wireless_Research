"""Statistical regression gates and exact deterministic coordinate checks."""
from pathlib import Path
import sys, json
import numpy as np,pandas as pd
from scipy.integrate import quad
from scipy.stats import beta
from ctmc_paths import *

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"review_gate/simulation/Paper_01_AFH/src"))
from afh.interference import transition, occupancy as archived_occupancy
P=.1;TAUS=(250.,2000.,8000.);N=200000
SEED=1978326

def bern_z(v,expected):
    m=v.mean();se=np.sqrt(expected*(1-expected)/len(v))
    return m,se,0. if se==0 and m==expected else (m-expected)/se
def continuous_z(v,expected):
    m=v.mean();se=v.std(ddof=1)/np.sqrt(len(v))
    return m,se,0. if se==0 and m==expected else (m-expected)/se
def row(tau,x,metric,obs,ref,sd,z,n):
    return dict(tau_us=tau,start=x,metric=metric,observed=obs,expected=ref,standard_error=sd,z=z,n=n)
def joint_u(p,tau,x,y):
    return quad(lambda t:transition(p,tau,t)[x,1]*transition(p,tau,T_US-t)[1,y],0,W_US,epsabs=1e-12,epsrel=1e-12)[0]/W_US
def jumps_probs(p,tau,x):
    rates=np.array([p,1-p])/tau
    rx,ry=rates[x],rates[1-x]
    zero=np.exp(-rx*T_US)
    one=quad(lambda t:rx*np.exp(-rx*t-ry*(T_US-t)),0,T_US)[0]
    return zero,one,1-zero-one

def main():
    # Exact grid-edge/right-continuity checks at handcrafted jumps.
    example=CTMCBatch(.1,2000,0,np.array([[.125,100.,560.,1000.],[0.2,559.9,np.inf,np.inf]]),
       np.array([[.125,2.],[np.inf,np.inf]]))
    t=np.array([-5.,-2.,-1.,-.125,-.124,0.,.125,.126,100.,560.,1000.])
    np.testing.assert_array_equal(example.states(t)[0],[0,1,1,0,0,0,1,1,0,1,0])
    assert example.end(1000)[0]==0
    np.testing.assert_allclose(example.overlap()[0],(100-.125)/560)
    np.testing.assert_allclose(example.overlap()[1],(559.9-.2)/560)
    assert np.max(abs(example.lattice_overlap()-example.overlap())-example.n_jumps(W_US)/DATA_TICKS)<1e-14
    for p in [0.,1.]:
        d=sample_batch(10,p,250.,int(p),np.random.default_rng(0))
        assert (d.overlap()==p).all() and (d.states()==int(p)).all()
    # Hand-constructed guard-only jumps; forward DATA occupancy is zero, but
    # a pre-DATA ON history and post-DATA ON transition must both remain in
    # filter's real support, not clamp to X(0) or X(W).
    g=CTMCBatch(.1,2000,0,np.array([[563.125]]),np.array([[.375]]))
    mask=g.states()[0]
    assert g.overlap()[0]==0 and mask[40]==0 and mask[4520-40]==0
    assert mask[36] and not mask[37] and not mask[40] # −.5 ON, −.375 OFF
    assert not mask[40+4504] and mask[40+4505] # 563.0 OFF, 563.125 ON
    np.testing.assert_array_equal(mask[1:],g.states(SAMPLE_TIMES_US[:-1]+1/FS_MHZ)[0])
    print("Exact guard-only support and one-sample shift parity PASS",flush=True)
    rows=[];summary=[];convergence=[]
    for tau in TAUS:
        for x in (0,1):
            b=draw_group(N,P,tau,x,SEED)
            u=b.overlap();v=b.lattice_overlap();end=b.end();j=b.n_jumps();jD=b.n_jumps(W_US)
            # Bound the discretization discrepancy by one sample per actual
            # in-window jump. Mask full waveform N would be >900 MB, so
            # explicitly compare masks on a random small subset instead.
            assert np.max(abs(v-u)-jD/DATA_TICKS)<2e-14
            for fs in (1.,2.,4.,8.,16.,32.):
                q=b.lattice_overlap(fs_mhz=fs)
                bound=jD/(W_US*fs)
                er=abs(q-u)
                assert np.max(er-bound)<2e-14
                convergence.append(dict(tau_us=tau,start=x,fs_mhz=fs,n=N,max_abs_fraction_error=er.max(),
                    mean_abs_fraction_error=er.mean(),max_analytic_bound=bound.max()))
            small=CTMCBatch(P,tau,x,b.forward_jumps_us[:2048],b.backward_distances_us[:2048])
            mask=small.states()
            np.testing.assert_allclose(mask[:,40:4520].mean(1),v[:2048],atol=1e-14,rtol=0)
            assert np.all(mask[:,40]==x)
            np.testing.assert_array_equal(mask[:,1:],small.states(SAMPLE_TIMES_US[:-1]+1/FS_MHZ))
            # Independent chronological state reconstruction on selected paths
            # at the actual sample times, including negative guard.
            for trial in range(64):
                ft=small.forward_jumps_us[trial]
                bt=small.backward_distances_us[trial]
                jumps=np.sort(np.r_[-bt[np.isfinite(bt)],ft[np.isfinite(ft)]])
                initial=x^(np.isfinite(bt).sum()%2)
                expected=initial^(np.searchsorted(jumps,SAMPLE_TIMES_US,side="right")%2)
                np.testing.assert_array_equal(mask[trial],expected.astype(bool))
            # Independent actual pinned exact interval occupancy function on
            # a small trajectory subset, including zero/multiple transitions.
            for trial in range(256):
                times=b.forward_jumps_us[trial];times=times[np.isfinite(times)]
                edges=np.r_[0.,times,T_US]
                on=((x+np.arange(len(edges)-1))%2)==1
                spans=np.column_stack((edges[:-1],edges[1:]))[on]
                ref=archived_occupancy(spans,[0.],W_US)[0]
                assert abs(ref-u[trial])<2e-14
            u_bar=P+(x-P)*tau/W_US*(-np.expm1(-W_US/tau))
            refs=[("endpoint_ON",end==1,transition(P,tau,T_US)[x,1],bern_z),
                  ("occupancy",u,u_bar,continuous_z),
                  ("joint_U_end_OFF",u*(end==0),joint_u(P,tau,x,0),continuous_z),
                  ("joint_U_end_ON",u*(end==1),joint_u(P,tau,x,1),continuous_z)]
            probs=jumps_probs(P,tau,x)
            refs.extend([(k,y,z,bern_z) for k,y,z in zip(("no_jump","one_jump","multi_jump"),(j==0,j==1,j>=2),probs)])
            # Backward path law conditioned on X0, sampled at –5us.
            back=b.states(np.array([-GUARD_US]))[:,0]
            refs.append(("prehistory_ON",back,transition(P,tau,GUARD_US)[x,1],bern_z))
            for name,vals,theory,fn in refs:
                obs,se,z=fn(vals,theory)
                rows.append(row(tau,x,name,obs,theory,se,z,N))
                assert abs(z)<5.5,(tau,x,name,z)
            summary.append(dict(tau_us=tau,start=x,n=N,x_end1_obs=end.mean(),x_end1_theory=transition(P,tau,T_US)[x,1],
                u_mean=u.mean(),u_mean_theory=u_bar,p_multi_jump=np.mean(j>=2),p_multi_jump_theory=probs[2],
                max_jumps=int(j.max()),sample_fraction_max_abs_error=np.max(abs(u-v)),
                sample_fraction_mean_abs_error=np.mean(abs(u-v)),sample_fraction_analytic_bound=np.max(jD)/DATA_TICKS))
    a=pd.DataFrame(rows);s=pd.DataFrame(summary)
    a.to_csv(HERE/"trajectory_statistics.csv",index=False,float_format="%.17g")
    s.to_csv(HERE/"trajectory_summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(convergence).to_csv(HERE/"lattice_convergence.csv",index=False,float_format="%.17g")
    print(s.to_string(index=False,float_format=lambda v:f"{v:.8g}"))
    print("Largest absolute standardized discrepancy over",len(a),"checks:",abs(a.z).max())
    print("PASS: continuous path endpoint law, occupancy and joint occupation/endpoint moments, zero/one/multijump probabilities, reversible prehistory, right-continuity and sampled-occupancy bound.")
    # Test the actual used waveform trajectory samples with deterministic seeds.
    # Pooled stationary weighting of start strata is model prior, not 50/50.
if __name__=="__main__":main()
