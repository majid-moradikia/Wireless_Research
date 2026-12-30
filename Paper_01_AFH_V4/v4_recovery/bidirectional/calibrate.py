"""Independent response calibration, 36 joint continuous-stratum pairs.
No source outcome/table consulted when setting sample allocation.
"""
from receiver import *
import time,json,hashlib
MASTER=426752463; N_ATOM=2048; N_DYN=512
rng=lambda *tags:np.random.default_rng(np.random.SeedSequence([MASTER,*tags]))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    t0=time.monotonic(); rx=ReversePHY()
    n=np.full((6,6),N_DYN,np.int64); n[:2,:2]=N_ATOM
    # Independent path samples across pairs: bank then disjoint contiguous slices.
    X=[stratum_masks(int(n[z].sum()),z,P,TAUX,rng(1,z),RESPONSE_SUPPORT,RESPONSE_TIMES) for z in range(6)]
    Y=[stratum_masks(int(n[:,z].sum()),z,P,TAUY,rng(2,z),RESPONSE_SUPPORT,RESPONSE_TIMES) for z in range(6)]
    counts=np.zeros((4,3,37,6,6),np.int64)
    for zx in range(6):
        for zy in range(6):
            xx=X[zx][n[zx,:zy].sum():n[zx,:zy+1].sum()]
            yy=Y[zy][n[:zx,zy].sum():n[:zx+1,zy].sum()]
            err=rx.simulate(xx,yy,rng(3,zx,zy))
            counts[...,zx,zy]=err.sum(-1)
        print('calibrated X stratum',zx,'time',round(time.monotonic()-t0,2),flush=True)
    q=counts/n
    # Pool inactive-side strata to impose structural independence exactly.
    q[0]=np.broadcast_to((counts[0].sum((-1,-2))/n.sum())[...,None,None],q[0].shape)
    q[1]=np.broadcast_to((counts[1].sum(-1)/n.sum(-1))[...,None],q[1].shape)
    q[2]=np.broadcast_to((counts[2].sum(-2)/n.sum(-2))[...,None,:],q[2].shape)
    assert (q>=0).all() and (q<=1).all()
    CX=components(RESPONSE_SUPPORT,P,TAUX);CY=components(RESPONSE_SUPPORT,P,TAUY)
    G=np.einsum('...uv,xux1,yvy1->...xyx1y1',q,CX,CY,optimize=True) if False else np.einsum('...uv,aub,cvd->...acbd',q,CX,CY,optimize=True).reshape(4,3,37,4,4)
    PP=Pz(RESPONSE_SUPPORT)
    assert G.min()>=0 and (G-PP).max()<4e-15
    np.savez_compressed(HERE/'response_calibration.npz',q=q,counts=counts,n=n,G=G,phase_quarters=PHASES,channels=CHANNELS,scenarios=np.array(SCENARIOS),master=MASTER,px=P,py=P,taux=TAUX,tauy=TAUY)
    pi=np.array([.9,.1]);piz=np.kron(pi,pi);m=np.einsum('i,scnij->scn',piz,G)
    # above dims G scenarios,phase,channel,state,state; einsum sums j.
    print('calibration marginal PER min/max',[(float(x.min()),float(x.max())) for x in m],flush=True)
    print('wrote',n.sum(),'trials/phase/channel paired across scenarios, elapsed',time.monotonic()-t0,flush=True)
    (HERE/'response_calibration_metadata.json').write_text(json.dumps(dict(seed=MASTER,n_trials_each_channel_phase=int(n.sum()),n_atom_pair=N_ATOM,n_other_pair=N_DYN,
        sampling='Disjoint independent X and Y conditional-path subsets for each pair; independent random guarded response bit blocks and noise; scenarios/phase/channel paired within trial. Pool over irrelevant source strata when disabled. No smoothing.',
        assumptions=dict(px=P,taux_us=TAUX,py=P,tauy_us=TAUY,L=80,support_us=90,external_on=-72,collocated_peak_admitted=-90,desense_db=3),
        source_sha256={p.name:sha(p) for p in [HERE/'calibrate.py',HERE/'receiver.py',ROOT/'review_gate/wireless/pinned/pilot.json',ROOT/'trajectory_step1/waveform/trajectory_phy.py',ROOT/'trajectory_step2/kernel/trajectory_kernel.py']},
        output_sha256=sha(HERE/'response_calibration.npz'),seconds=time.monotonic()-t0),indent=2)+'\n')
if __name__=='__main__':main()
