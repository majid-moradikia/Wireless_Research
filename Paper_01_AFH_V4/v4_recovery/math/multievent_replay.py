"""Restore V4 multi-event analytics on the existing fixed schedules.
Design: three disjoint independent held block groups for an unbiased triple
product; full 64-bank empirical-law plug-in for finite session count/hit PMF.
No refitting or waveform re-simulation. Results conditional on fixed schedule
and separately fresh iid event block assumption. Run from any directory.
"""
from __future__ import annotations
import json,itertools,sys,time,math,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
N=6000; PI=C.PI; T=(C.transition(.1,8000,10000.));EXTRA=C.transition(.1,8000,6000.);ONE=np.ones(2)
L=37**2
SCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz';BANK=ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz'
PRED=ROOT/'trajectory_step4/direct/stationary_prediction.json'
POL=('B2-A','B2-M','B5-R')
def lut(f,codes,seed):
    n=len(f)
    left=np.einsum('bixy,bjyz->ijbxz',f[:,0],f[:,1],optimize=False).reshape(L,n,2,2)
    right=np.einsum('bixy,bjyz->ijbxz',f[:,2],f[:,3],optimize=False).reshape(L,n,2,2)@EXTRA
    masks=[(x.sum((2,3))>0)@ (np.uint64(1)<<np.arange(n,dtype=np.uint64)) for x in (left,right)]
    r=np.random.default_rng(seed);seq=np.vstack((r.integers(0,37,(1024,4)),np.arange(37).reshape(-1,1).repeat(4,axis=1)))
    verify=C.encode(seq);active=np.unique(np.r_[codes,verify]);a=active//L;b=active%L;keep=(masks[0][a]&masks[1][b])!=0
    live=active[keep];out=np.zeros((L*L,2,2))
    for i in range(0,len(live),1024):
        v=live[i:i+1024];out[v]=(left[v//L]@right[v%L]).mean(1)
    ref=np.broadcast_to(np.eye(2),(len(seq),n,2,2)).copy()
    for s in range(4):ref=ref@f[:,s,seq[:,s]].transpose(1,0,2,3)
    ref=(ref@EXTRA).mean(1)
    np.testing.assert_allclose(out[verify],ref,rtol=1e-12,atol=3e-15)
    assert np.max(out-T)<=2e-15 and out.min()>=0
    return out,float(np.max(np.abs(out[verify]-ref)))
def rowmat(a,M):
    return np.einsum('bi,bij->bj',a,M,optimize=False)
def count_and_run(K):
    # rows indexed by independent fixed session, then 6000 events.
    batch=K.shape[0];s=np.broadcast_to(PI,(batch,2)).copy();a0=s.copy();z=np.zeros_like(s)
    a1=z.copy();a2=z.copy();a3=z.copy()
    mom1=z.copy();mom2=z.copy()
    w2=np.array([s.copy(),z.copy()]);w3=np.array([s.copy(),z.copy(),z.copy()])
    hit2=z.copy();hit3=z.copy()
    e_pair=np.zeros(batch);e_triple=np.zeros(batch)
    for i in range(K.shape[1]):
        ll=K[:,i];jj=T-ll
        np.maximum(jj,0,out=jj)
        a0,a1,a2,a3=(rowmat(a0,jj),rowmat(a1,jj)+rowmat(a0,ll),rowmat(a2,jj)+rowmat(a1,ll),a3@T+rowmat(a2,ll))
        mom1,mom2=(mom1@T+rowmat(s,ll),mom2@T+2*rowmat(mom1,ll))
        hit2+=rowmat(w2[1],ll);hit3+=rowmat(w3[2],ll)
        w2=np.array([rowmat(w2.sum(0),jj),rowmat(w2[0],ll)])
        w3=np.array([rowmat(w3.sum(0),jj),rowmat(w3[0],ll),rowmat(w3[1],ll)])
        if i>=1:e_pair+=rowmat(PI@K[:,i-1],ll)@ONE
        if i>=2:e_triple+=rowmat(rowmat(PI@K[:,i-2],K[:,i-1]),ll)@ONE
    count=np.stack([a.sum(1) for a in [a0,a1,a2,a3]],1)
    mu=mom1.sum(1);var=mom2.sum(1)+mu-mu**2
    hp2=hit2.sum(1);hp3=hit3.sum(1)
    assert np.allclose(count.sum(1),1,atol=5e-12)
    assert np.min(count)>=0 and np.min(var)>-5e-12
    np.testing.assert_allclose(mu,(PI@K@ONE).sum(1),atol=5e-12,rtol=3e-12)
    assert np.all(hp2<=e_pair+3e-15) and np.all(hp3<=e_triple+3e-15)
    assert np.all(hp3<=hp2+1e-15) and np.all(hp2<=count[:,2]+count[:,3]+3e-15) and np.all(hp3<=count[:,3]+3e-15)
    # Independently check rare run first-hit probabilities against complement (absolute scale).
    np.testing.assert_allclose(hp2,1-w2.sum((0,2)),atol=5e-12,rtol=0)
    np.testing.assert_allclose(hp3,1-w3.sum((0,2)),atol=5e-12,rtol=0)
    return np.column_stack((count,mu,var,hp2,hp3,e_pair,e_triple))
def main():
    start=time.monotonic();pred=json.loads(PRED.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(SCH)==pred['schedule_sha256'] and sha(BANK)==pred['eval_file_sha256']
    z=np.load(BANK);a=np.load(SCH)['active'];assert a.shape==(7,3,3,32,N)
    codes=np.empty_like(a,dtype=np.uint32)
    for u in range(7):
        plan=C.encode(C.plan_for(u+1,False));codes[u]=plan[a[u],C.INDICES]
        print('UID',u+1,round(time.monotonic()-start,2),flush=True)
    triple=[]; sess=[]; errs=[]
    for p in range(3):
        h=codes[:,p]; uniq=np.unique(h);f=z['F_high'][p]; grps=[f[:21],f[21:42],f[42:]]
        assert sum(map(len,grps))==64
        ks=[]
        for g,b in enumerate(grps):
            k,err=lut(b,uniq,897611+p*10+g);ks.append(k);errs.append(err)
        # contiguous group sizes 21/21/22; all six distinct assignments weighted equally
        # Split estimates made per session to limit memory, then average sessions.
        for m,policy in enumerate(POL):
            hb=h[:,m].reshape(-1,N)
            M=np.zeros((*hb.shape,2,2))
            for g,k in enumerate(ks):M+=len(grps[g])/64*k[hb]
            rr=count_and_run(M);print('phase',p+1,policy,'count/run done',round(time.monotonic()-start,2),flush=True)
            for i in range(len(hb)):
                k=[x[hb[i]] for x in ks]
                triple_r=triple_i=0.
                for order in itertools.permutations(range(3)):
                    A,B,D=[k[j] for j in order]
                    j=rowmat(rowmat(PI@A[:-2],B[1:-1]),D[2:])@ONE
                    ind=(PI@A[:-2]@ONE)*(PI@B[1:-1]@ONE)*(PI@D[2:]@ONE)
                    triple_r+=j.mean()/6;triple_i+=ind.mean()/6
                    assert np.all(j<=PI@A[:-2]@ONE+3e-15) and j.min()>=0
                u,i0=divmod(i,32)
                triple.append((u+1,p+1,policy,i0,float(triple_r),float(triple_i)))
                sess.append((u+1,p+1,policy,i0,*map(float,rr[i])))
            del M
        del ks,k
        print('phase',p+1,'complete',round(time.monotonic()-start,2),flush=True)
    keys=['p0','p1','p2','p3plus','mean_count','var_count','p_any_run2','p_any_run3','mean_windows2','mean_windows3']
    result={}
    for policy in POL:
        s=np.array([r[4:] for r in sess if r[2]==policy]);t=np.array([r[4:] for r in triple if r[2]==policy]);assert len(s)==672
        result[policy]={'sessions':len(s),**dict(zip(keys,map(float,s.mean(0)))),'triple_split_per_start':float(t.mean(0)[0]),'triple_independent_split_per_start':float(t.mean(0)[1])}
    np.testing.assert_allclose(result['B5-R']['mean_count']/N*1e6,pred['new_high']['point_ppm'],atol=2e-9,rtol=1e-10)
    import csv
    with (HERE/'multi_event_per_session.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['uid','phase','policy','initial_index',*keys,'triple_split_per_start','triple_independent_split_per_start']);w.writerows([(*s,*t[4:]) for s,t in zip(sess,triple)])
    out=dict(sessions_per_policy=672,events_per_session=N,eligible_triplet_starts_per_policy=672*(N-2),bank_group_sizes=[21,21,22],max_lut_abs_error=max(errs),scope='primary high held empirical block law; fixed schedule; full-session count/run only plug-in; split triple averages all six assignments; not waveform-observed',source_sha256={str(x.relative_to(ROOT)):sha(x) for x in [BANK,SCH,PRED]},summary=result,elapsed_s=time.monotonic()-start)
    (HERE/'multievent_replay.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
