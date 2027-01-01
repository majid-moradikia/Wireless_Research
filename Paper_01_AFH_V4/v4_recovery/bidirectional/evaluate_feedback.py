"""Outcome-agnostic, frozen-position paired overhead diagnostics and validation.
Seed/n fixed prior to reading results. Not policy optimization or rare-event validation."""
from joint_kernel import *
import feedback_intervals
import sys,time
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as cc
N=8192; SEED=53182467
def positions():
    rng=np.random.default_rng(SEED)
    vals=rng.integers(0,7*3*32*6000,N)
    uid,phase,j,event=np.unravel_index(vals,(7,3,32,6000))
    aa=[int(cc.S23['test_aa_hex'][u+1],16) for u in range(7)]
    active=np.load(ROOT/'trajectory_step3/replay/tau8000/schedules.npz')['active']
    # B0 all-37 index 0; B2-M and B5-R unchanged frozen trajectory schedules.
    assert len(cc.BANK[0])==37
    maps=np.array([np.zeros(N,np.uint8),active[uid,phase,1,j,event],active[uid,phase,2,j,event]])
    h=np.array([[cc.csa2_channels(aa[u],int((jj*2048+ee)%65536),cc.BANK[m],4)
                    for u,jj,ee,m in zip(uid,j,event,ma)] for ma in maps])
    return uid,phase,j,event,maps,h

def run():
    t=time.monotonic(); uid,phase,j,event,maps,h=positions()
    out=np.empty((3,4,3,N,6));out.fill(np.nan)
    # All source scenarios for B5-R alpha=.5 and all policies for combined.
    # Vary feedback recognition only on B5-R combined, all else fixed.
    for p in range(3):
        i=np.flatnonzero(phase==p)
        print('phase',p,'count',len(i),'secs',time.monotonic()-t,flush=True)
        for sc in range(4):
            parts=marked_parts(sc,p,.5)
            for method in ([0,1,2] if sc==3 else [2]):
                out[method,sc,1,i]=metrics(parts,h[method,i])
                print('nominal',p,sc,method,'secs',time.monotonic()-t,flush=True)
        for ia in (0,2):
            parts=marked_parts(3,p,ALPHAS[ia]);out[2,3,ia,i]=metrics(parts,h[2,i])
    np.testing.assert_allclose(out[2,0,1,:,0],out[2,2,1,:,0],atol=1e-16)
    np.testing.assert_allclose(out[2,1,1,:,0],out[2,3,1,:,0],atol=1e-16)
    for k in (1,2,3):assert (out[2,3,0,:,k]+1.e-14>=out[2,3,1,:,k]).all() and (out[2,3,1,:,k]+1e-14>=out[2,3,2,:,k]).all()
    np.testing.assert_allclose(out[2,3,0,:,5],out[2,3,2,:,5],atol=2e-15)
    np.savez_compressed(HERE/'frozen_position_feedback.npz',metrics=out,idx=np.column_stack([uid,phase,j,event]),maps=maps,hops=h,seed=SEED,methods=['B0','B2-M','B5-R'],scenarios=SCENARIOS,alphas=ALPHAS,dimensions=METRICS)
    rows=[]
    for method,sc,ia in np.ndindex((3,4,3)):
        x=out[method,sc,ia]
        if np.isnan(x).any():continue
        rows.append(dict(method=['B0','B2-M','B5-R'][method],scenario=SCENARIOS[sc],alpha=ALPHAS[ia],mean=x.mean(0).tolist(),position_se=(x.std(0,ddof=1)/np.sqrt(N)).tolist()))
    # Paired contrasts against combined B5-R reference; descriptive finite-bank
    # standard errors for our sampling of positions only.
    pairs=[]
    for method,sc,ia in np.ndindex((3,4,3)):
        x=out[method,sc,ia]
        if np.isnan(x).any() or (method,sc,ia)==(2,3,1):continue
        diff=x-out[2,3,1]
        pairs.append(dict(method=['B0','B2-M','B5-R'][method],scenario=SCENARIOS[sc],alpha=ALPHAS[ia],difference=diff.mean(0).tolist(),paired_position_se=(diff.std(0,ddof=1)/np.sqrt(N)).tolist()))
    (HERE/'frozen_position_summary.json').write_text(json.dumps(dict(n=N,seed=SEED,metrics=METRICS,rows=rows,contrasts_vs_B5R_combined_alpha_05=pairs),indent=2)+'\n')
    print('finished',time.monotonic()-t)
def direct_summary():
    """Recompute the direct-trial summary in a disposable full-evidence copy."""
    rows = []
    n = feedback_intervals.TRIALS
    with np.load(HERE / "direct_joint_trials.npz", allow_pickle=False) as f:
        out = f["outcomes"]
        if out.shape != (3, 4, 3, n, 6) or tuple(METRICS) != feedback_intervals.METRICS:
            raise ValueError("Unexpected direct trial layout")
        np.testing.assert_array_equal(f["scenarios"], SCENARIOS)
        np.testing.assert_array_equal(f["alphas"], ALPHAS)
        for case, sc, ia in np.ndindex(out.shape[:3]):
            phase = f["phases"][case] - 1
            hop = f["cases"][case:case+1]
            a = ALPHAS[ia]
            blocks = metrics(marked_parts(sc, phase, a), hop, return_blocks=True)[0]
            x = out[case, sc, ia]
            rows.append(dict(case=case, scenario=SCENARIOS[sc], alpha=a,
                             model=blocks.mean(0).tolist(),
                             model_block_se=(blocks.std(0, ddof=1)/np.sqrt(len(blocks))).tolist(),
                             direct=x.mean(0).tolist(),
                             direct_se=(x.std(0, ddof=1)/np.sqrt(n)).tolist()))
    report = feedback_intervals.summarize(rows, n)
    # Keep both the frozen evidence and the public reconstruction intact.
    destination = HERE / "direct_joint_summary_replay_v2.json"
    feedback_intervals.write_new(report, destination)
    print("Direct max abs", report["max_abs_error"], "saved", destination.name)
if __name__=='__main__':
    if '--direct' in sys.argv:direct_summary()
    else:run()
