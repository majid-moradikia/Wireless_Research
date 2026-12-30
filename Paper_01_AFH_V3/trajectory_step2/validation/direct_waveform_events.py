#!/usr/bin/env python3
"""Independent direct whole-event shifted-path waveform trials.

Actual binary CTMC gate and original desired two-path GFSK. All four potential
DATA attempts evaluated, independent raw noise supports (shifted [0,570] us
inside successive 1-ms intervals), continuous path with no reinitialization.
Compare specified finite block bank laws (fixed b, shared one b for event,
or iid b per attempt) and independent fully random guarded blocks. Common
random path/noise across comparisons only, never across subevents. Separate
seeds from kernel calibration. No use of F to simulate trial errors.
"""
from pathlib import Path
import sys, time, hashlib, json, argparse
import numpy as np,pandas as pd
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"trajectory_step1/ctmc"))
sys.path.insert(0,str(WORK/"trajectory_step1/waveform"))
from ctmc_paths import sample_batch
from trajectory_phy import TrajectoryPHY,project_noise,_packet_error,MASK_SAMPLES
P=.1;M=4;T_US=1000.;FS_MHZ=8
TAUS=(250.,2000.)
CHANNELS=(1,4,9,14,29)
SEQS=((1,4,9,14),(1,14,29,14),(4,4,4,4))
N=2048;BATCH=64
SEED=7918632

def seed(tau,*stream):
    return np.random.default_rng(np.random.SeedSequence([SEED,int(tau),*stream]))
def proper(rng,shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
def cp(e,n,alpha=.05):
    return (0. if e==0 else float(beta.ppf(alpha/2,e,n-e+1)),1. if e==n else float(beta.ppf(1-alpha/2,e+1,n-e)))
def paired(a,b):
    n=len(a);w=int((a&~b).sum());z=int((~a&b).sum())
    l1,h1=cp(w,n,.025);l2,h2=cp(z,n,.025)
    return (w-z)/n,l1-h2,h1-l2,w,z

def masks_for_event(tau,n):
    prior=seed(tau,1).random(n)<P
    ticks=np.arange(MASK_SAMPLES)[None,:]+np.arange(M)[:,None]*(T_US*FS_MHZ)
    # Exact disjoint RF white sample indices. 570us inclusive support.
    assert np.unique(ticks).size==M*MASK_SAMPLES
    assert np.all(ticks[1:,0]-ticks[:-1,-1]==3440)
    times=ticks/FS_MHZ
    masks=np.empty((n,M,MASK_SAMPLES),bool)
    y=np.empty(n,np.int8)
    raw={}
    for x in (0,1):
        ids=np.flatnonzero(prior==x)
        ct=sample_batch(len(ids),P,tau,x,seed(tau,11,x),horizon_us=M*T_US,backward_us=0.)
        # One genuine CTMC path per event through all four shifted supports.
        masks[ids]=ct.states(times.ravel()).reshape(len(ids),M,MASK_SAMPLES)
        y[ids]=ct.end(M*T_US)
        shifts=ct.states(np.arange(M)*T_US)
        np.testing.assert_array_equal(masks[ids,:,0],shifts)
        raw[f"forward_x{x}"]=ct.forward_jumps_us
        raw[f"ids_x{x}"]=ids
    assert np.array_equal(masks[:,0,0],prior)
    raw.update(prior=prior,end=y,support_ticks=ticks.astype(np.int32))
    return masks,y,raw

def gated_outcomes(phy,masks,bank,channels,tau):
    n=len(masks);bcount=len(bank);K=len(channels)
    fixed=np.empty((n,M,bcount,K),bool)
    rand=np.empty((n,M,K),bool)
    # Cache exact finite-bank deterministic desired boundary sequences; no
    # packet-averaged signal approximations. Random iid desired recomputed.
    s0,sd,truth=phy.prepare_desired(bank)
    for slot in range(M):
        nt_rng=seed(tau,21,slot);nx_rng=seed(tau,22,slot);bits_rng=seed(tau,23,slot)
        for a in range(0,n,BATCH):
            z=min(a+BATCH,n);l=z-a
            gate=masks[a:z,slot]
            thermal=proper(nt_rng,(l,MASK_SAMPLES));ext=proper(nx_rng,(l,MASK_SAMPLES))
            td,_,gd=project_noise(thermal,ext,gate,phy.h,method="polyphase")
            t_sig=td*phy.nscale
            random_bits=bits_rng.integers(0,2,(l,bank.shape[1]),dtype=np.uint8)
            rs0,rsd,rtruth=phy.prepare_desired(random_bits)
            for j,k in enumerate(channels):
                r_sig=phy.a*rs0+phy.b[k]*rsd
                rand[a:z,slot,j]=_packet_error(r_sig,t_sig,gd,phy.jscale[k],rtruth)
                for b in range(bcount):
                    signal=np.broadcast_to(phy.a*s0[b]+phy.b[k]*sd[b],(l,s0.shape[-1]))
                    labels=np.broadcast_to(truth[b],(l,truth.shape[-1]))
                    fixed[a:z,slot,b,j]=_packet_error(signal,t_sig,gd,phy.jscale[k],labels)
            if a==0 and slot==0:
                # Exact independent slow full waveform API parity within same
                # actual trial inputs (all channels and all bank blocks).
                for b in range(bcount):
                    chk=phy.evaluate_given_draws(gate,channels,bank[b],thermal,ext,projection="fft",detector="phase")
                    np.testing.assert_array_equal(fixed[a:z,slot,b],chk["gated"])
                chk=phy.evaluate_given_draws(gate,channels,random_bits,thermal,ext,projection="fft",detector="phase")
                np.testing.assert_array_equal(rand[a:z,slot],chk["gated"])
        print(f"tau {tau:g}us independent waveform attempt {slot+1}/{M} complete",flush=True)
    return fixed,rand

def raw_rows(tau,fixed,rand,endpoint,bsh,bi,channels,bank_count):
    n=len(fixed);rows=[];ep=[];pair=[]
    ti=np.arange(n)[:,None];si=np.arange(M)[None,:]
    ix={k:j for j,k in enumerate(channels)}
    for sq in SEQS:
        c=np.array([ix[k] for k in sq])[None,:]
        # Select correct channel column per attempt, then B labels according
        # to law. Finite-bank shared and iid use the same uniform bank prior.
        sub=np.stack([fixed[:,i,:,ix[k]] for i,k in enumerate(sq)],axis=1)
        rs=np.stack([rand[:,i,ix[k]] for i,k in enumerate(sq)],axis=1)
        outcomes={f"fixed{b}":sub[:,:,b].all(1) for b in range(bank_count)}
        outcomes["shared"]=sub[ti,si,np.broadcast_to(bsh[:,None],(n,M))].all(1)
        outcomes["iid_bank"]=sub[ti,si,bi].all(1)
        outcomes["iid_random_bits"]=rs.all(1)
        for name,v in outcomes.items():
            e=int(v.sum());lo,hi=cp(e,n)
            rows.append(dict(tau_us=tau,sequence="-".join(map(str,sq)),law=name,n_events=n,
                 misses=e,direct_risk=e/n,direct_ci95_lo=lo,direct_ci95_hi=hi))
            for y in (0,1):
                e=int((v&(endpoint==y)).sum());lo,hi=cp(e,n)
                ep.append(dict(tau_us=tau,sequence="-".join(map(str,sq)),law=name,end=y,n_events=n,
                     joint_miss_count=e,direct_joint_risk=e/n,direct_ci95_lo=lo,direct_ci95_hi=hi))
        e,lo,hi,w,z=paired(outcomes["shared"],outcomes["iid_bank"])
        pair.append(dict(tau_us=tau,sequence="-".join(map(str,sq)),n_events=n,shared_minus_iid_bank=e,
              paired_ci95_lo=lo,paired_ci95_hi=hi,shared_miss_only=w,iid_miss_only=z))
    return rows,ep,pair

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank",type=Path,default=HERE.parent/"kernel/block_bank.npy")
    ap.add_argument("--n",type=int,default=N)
    ap.add_argument("--out",type=Path,default=HERE)
    args=ap.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    bank=np.load(args.bank)
    assert bank.ndim==2 and bank.shape[1]==592 and bank.shape[0]==3
    assert np.all((bank==0)|(bank==1))
    assert (bank[0]==0).all() and np.array_equal(bank[1],np.arange(592)%2)
    phy=TrajectoryPHY()
    n=args.n
    meta=dict(n_events_per_tau=n,taus=TAUS,channels=CHANNELS,sequences=SEQS,bank_shape=list(bank.shape),
       bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(),seed=SEED,groups=[],
       scope="Independent complete shifted-path finite-bank shared/iid and iid random guarded-block DATA event trial; no full controller/ACK/hardware validation.",
       paired="Common CTMC path and raw noises among block laws and across channels; different independent noise streams per subevent (disjoint time support); events independent. Bank weights equal. All potential attempts evaluated.",
       confidence="Direct event-level exact pointwise Clopper-Pearson; paired shared minus iid-bank via two Bonferroni discordant CP intervals; no simultaneous claim.")
    np.save(out/"direct_block_bank.npy",bank)
    rows=[];ep=[];pair=[];t0=time.monotonic()
    for tau in TAUS:
        masks,y,raw=masks_for_event(tau,n)
        fixed,rand=gated_outcomes(phy,masks,bank,list(CHANNELS),tau)
        rng=seed(tau,31)
        bsh=rng.integers(bank.shape[0],size=n);bi=rng.integers(bank.shape[0],size=(n,M))
        result=out/f"direct_tau{int(tau)}.npz"
        np.savez_compressed(result,**raw,fixed_errors=fixed,iid_random_errors=rand,
             shared_b=bsh,iid_b=bi,channels=np.array(CHANNELS),bank=bank)
        r,e,p=raw_rows(tau,fixed,rand,y,bsh,bi,CHANNELS,len(bank))
        rows+=r;ep+=e;pair+=p
        pd.DataFrame(rows).to_csv(out/"direct_waveform_events.csv",index=False,float_format="%.17g")
        pd.DataFrame(ep).to_csv(out/"direct_waveform_endpoints.csv",index=False,float_format="%.17g")
        pd.DataFrame(pair).to_csv(out/"direct_waveform_shared_vs_iid.csv",index=False,float_format="%.17g")
        meta["groups"].append(dict(tau_us=tau,file=result.name,sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
                   end_on=int(y.sum()),prior_on=int(raw["prior"].sum()),elapsed_s=time.monotonic()-t0))
        (out/"direct_waveform_provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(pd.DataFrame(r)[["tau_us","sequence","law","misses","direct_risk","direct_ci95_lo","direct_ci95_hi"]].to_string(index=False,float_format=lambda v:f"{v:.7g}"),flush=True)
        print("PASS exact first-batch FFT/phase parity and shifted event raw simulation. Elapsed",round(time.monotonic()-t0,2),"s",flush=True)
    print("PASS actual waveform direct event simulation, independent attempt noise and shared-block handling.",flush=True)
if __name__=="__main__":main()
