"""Fixed, predeclared mixed-hop diagnostic event trials with independently
drawn stationary joint CTMCs, fresh guarded DATA block per event reused across
slots, actual sampled forward/response waveforms and recognition branching.
These deliberately repeated sequences diagnose model composition, not CSA#2
selection or primary rare-event certification.
"""
from receiver import *
from receiver import _white,_packet_error
import time,json
MASTER=30984259; N=2048
CASES=[(0,(2,30,30,2)),(1,(2,11,11,2)),(2,(2,20,20,2))]
BATCH=64
def outcomes(df,af,recognition,ar=.5):
    n=len(df); z=np.zeros(n,dtype=np.uint8);T=np.zeros(n);D=np.zeros(n);A=np.zeros(n)
    for s in range(4):
        active=z!=2; dup=z==1;T+=active;D+=dup
        goodD=active&~df[:,s]
        response=active & (~df[:,s] | (recognition[:,s]<ar))
        A+=response
        delivered=dup|goodD
        z[delivered]=1
        z[delivered&response&~af[:,s]]=2
    return np.column_stack((z==0,z<2,T,D,A,D>0))
def run():
    t0=time.monotonic(); r=ReversePHY();f=r.forward
    timesD=np.arange(4)[:,None]*SE+np.arange(MASK_SAMPLES)[None,:]*1e6/FS
    timesA=np.arange(4)[:,None]*SE+A_OFFSET+RESPONSE_TIMES[None,:]
    times=np.concatenate((timesD.ravel(),timesA.ravel()))
    out=np.empty((3,4,3,N,6)) # case, source, recognition, trial, metric
    for c,(phase,hop) in enumerate(CASES):
        rng=np.random.default_rng(np.random.SeedSequence([MASTER,c]))
        for lo in range(0,N,BATCH):
            hi=min(lo+BATCH,N); n=hi-lo
            masks=sampled_full_masks(n,P,TAUX,rng,times)
            xd=masks[:,:4*MASK_SAMPLES].reshape(n,4,MASK_SAMPLES)
            xa=masks[:,4*MASK_SAMPLES:].reshape(n,4,len(RESPONSE_TIMES))
            ya=sampled_full_masks(n,P,TAUY,rng,timesA.ravel()).reshape(n,4,len(RESPONSE_TIMES))
            bits=rng.integers(0,2,(n,L+2*modem.GUARD),dtype=np.uint8)
            s0,sd,truth=f.prepare_desired(bits)
            fd=np.empty((2,n,4),bool);fa=np.empty((4,n,4),bool)
            for s,k in enumerate(hop):
                noise0,noise1=_white(rng,(n,MASK_SAMPLES)),_white(rng,(n,MASK_SAMPLES))
                therm,_,gated=project_noise(noise0,noise1,xd[:,s],f.h)
                therm*=f.nscale
                signal=f.a*s0+r.b[phase,k]*sd
                fd[0,:,s]=_packet_error(signal,therm,gated,np.zeros(n),truth)
                fd[1,:,s]=_packet_error(signal,therm,gated,np.full(n,f.jscale[k]),truth)
                rb=rng.integers(0,2,(n,RESPONSE_BITS+2*modem.GUARD),dtype=np.uint8)
                gr=tuple(_white(rng,(n,len(RESPONSE_TIMES))) for _ in range(3))
                fa[:,:,s]=r.evaluate(rb,xa[:,s],ya[:,s],*gr,[phase],[k])[:,0,0]
            u=rng.random((n,4))
            for sc in range(4):
                ff=fd[sc%2]
                for ia,a in enumerate(ALPHAS):
                    out[c,sc,ia,lo:hi]=outcomes(ff,fa[sc],u,a)
            # Direct forward receiver invariant to feedback conditions.
            for i,j in ((0,2),(1,3)):
                assert np.array_equal(out[c,i,:,lo:hi,0],out[c,j,:,lo:hi,0])
        print('case',c,'secs',time.monotonic()-t0,'combined means',out[c,3,1].mean(0),flush=True)
    np.savez_compressed(HERE/'direct_joint_trials.npz',outcomes=out,cases=np.array([x[1] for x in CASES]),phases=np.array([x[0]+1 for x in CASES]),scenarios=np.array(SCENARIOS),alphas=np.array(ALPHAS),seed=MASTER)
    print('finished secs',time.monotonic()-t0)
if __name__=='__main__':run()
