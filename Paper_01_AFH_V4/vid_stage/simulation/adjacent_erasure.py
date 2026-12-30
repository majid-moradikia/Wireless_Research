"""Focused Section VI-D model-consistent adjacent offered DATA erasure risk.
See contract.json, written before evaluation. Uses only pinned Stage3 schedules
and new independent Step4 held bank; no event or RF outcome simulation.
"""
from __future__ import annotations
import csv, json, hashlib, sys, time, os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
SCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz'
OLD=ROOT/'trajectory_step4/replay/old/schedules.npz'
BANK=ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz'
PRED=ROOT/'trajectory_step4/direct/stationary_prediction.json'
EXTRA=C.transition(.1,8000,6000.)
MODELS=(('high','contiguous'),('low','contiguous'),('high','alternating'))
POL=('B2-A','B2-M','B5-R'); NB=64; N=C.N; PI=C.PI; HOPS=37; L=37**2
PRIMARY='high_contiguous'
STAT=('marginal','eligible_current','eligible_next','joint','independent','marginal_A','marginal_B','joint_AB','joint_BA','independent_AB','independent_BA')

def sha(p):return C.sha(p)
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

def lut(f,seed):
    """LUT of E_b[K_b(h)] (4 F matrices including 430us tails, plus extra gap).
    Dense pair contraction averages only after multiplication within each block.
    Verify against explicitly sequential matrix multiplication for 4,133 tuples.
    """
    f=np.asarray(f,float); assert f.shape==(32,4,37,2,2)
    n=f.shape[0]
    left=np.einsum('bixy,bjyz->ijbxz',f[:,0],f[:,1],optimize=False).reshape(L,n,2,2)
    right=np.einsum('bixy,bjyz->ijbxz',f[:,2],f[:,3],optimize=False).reshape(L,n,2,2)
    right=right@EXTRA
    result=np.empty((L*L,2,2))
    for x in range(2):
        ll=np.ascontiguousarray(left[:,:,x,:].reshape(L,n*2))
        for y in range(2):
            rr=np.ascontiguousarray(right[:,:,:,y].reshape(L,n*2))
            result[:,x,y]=(ll@rr.T).reshape(-1)/n
    assert np.all(result>=0) and np.max(result.sum(-1))<=1+2e-15
    # Rowwise stronger bound: event failure kernel <= unconditioned CTMC transition.
    assert np.max(result-C.transition(.1,8000,10000.))<=2e-15
    r=np.random.default_rng(seed)
    seq=np.vstack((r.integers(0,37,(4096,4)),np.arange(37).reshape(-1,1).repeat(4,axis=1)))
    ref=np.broadcast_to(np.eye(2),(len(seq),n,2,2)).copy()
    for s in range(4):
        ref=ref@f[:,s,seq[:,s]].transpose(1,0,2,3)
    ref=(ref@EXTRA).mean(1)
    err=float(np.max(np.abs(result[C.encode(seq)]-ref)))
    np.testing.assert_allclose(result[C.encode(seq)],ref,atol=2e-15,rtol=1e-13)
    # For pair products, only need left vector pi K and right vector K 1.
    return (np.einsum('x,hxy->hy',PI,result,optimize=False),result.sum(-1)),err

def metrics(a,b,h):
    """Given code sequence h for one fixed session, form cross-bank estimates."""
    la,ra=(x[h] for x in a); lb,rb=(x[h] for x in b)
    ma=la.sum(-1); mb=lb.sum(-1); m=(ma+mb)/2
    jab=np.einsum('ix,ix->i',la[:-1],rb[1:],optimize=False)
    jba=np.einsum('ix,ix->i',lb[:-1],ra[1:],optimize=False)
    iab=ma[:-1]*mb[1:]; iba=mb[:-1]*ma[1:]
    joint=(jab+jba)/2; independent=(iab+iba)/2
    tol=2e-15
    assert min(joint.min(),independent.min(),m.min()) >= 0
    assert np.max(jab-ma[:-1])<=tol and np.max(jab-mb[1:])<=tol
    assert np.max(jba-mb[:-1])<=tol and np.max(jba-ma[1:])<=tol
    # Binary state covariance identity after the last-F 430us plus 6000us gap.
    # la(x)/pi_x is conditional first erasure given next-event start state x.
    dab=PI.prod()*(la[:-1,1]/PI[1]-la[:-1,0]/PI[0])*(rb[1:,1]-rb[1:,0])
    dba=PI.prod()*(lb[:-1,1]/PI[1]-lb[:-1,0]/PI[0])*(ra[1:,1]-ra[1:,0])
    np.testing.assert_allclose(jab-iab,dab,atol=5e-16,rtol=1e-12)
    np.testing.assert_allclose(jba-iba,dba,atol=5e-16,rtol=1e-12)
    return dict(zip(STAT,(m.mean(),m[:-1].mean(),m[1:].mean(),joint.mean(),independent.mean(),ma.mean(),mb.mean(),jab.mean(),jba.mean(),iab.mean(),iba.mean())))

def ratios(r):
    return {**r,'marginal_ppm':r['marginal']*1e6,'eligible_current_ppm':r['eligible_current']*1e6,
            'pair_ppm':r['joint']*1e6,'independent_pair_ppm':r['independent']*1e6,
            'excess_pair_ppm':(r['joint']-r['independent'])*1e6,
            'conditional_next_miss':r['joint']/r['eligible_current'] if r['eligible_current'] else np.nan,
            'conditional_independent':r['independent']/r['eligible_current'] if r['eligible_current'] else np.nan,
            'enrichment':r['joint']/r['independent'] if r['independent'] else np.nan}

def aggregate(rows, group):
    keys=sorted({tuple(x[k] for k in group) for x in rows})
    groups={k:[] for k in keys}
    for r in rows:groups[tuple(r[k] for k in group)].append(r)
    out=[]
    for k,array in groups.items():
        n=len(array); val=ratios({s:float(np.mean([x[s] for x in array])) for s in STAT})
        out.append({**dict(zip(group,k)), 'sessions':n,'offered_events':n*N,'adjacent_opportunities':n*(N-1),'expected_adjacent_pairs':val['joint']*n*(N-1),**val})
    return out

if __name__=='__main__':
    t0=time.monotonic()
    H={p:sha(p) for p in (SCH,OLD,BANK,PRED,HERE/'contract.json')}
    assert H[SCH]==H[OLD]
    prediction=json.loads(PRED.read_text());assert H[SCH]==prediction['schedule_sha256'] and H[BANK]==prediction['eval_file_sha256']
    ss=np.load(SCH); a=ss['active']; assert a.shape==(7,3,3,32,N) and ss['policies'].tolist()==list(POL)
    np.testing.assert_array_equal(ss['uid'],np.arange(1,8)); np.testing.assert_array_equal(ss['phase'],np.arange(1,4)); np.testing.assert_array_equal(ss['j'],np.arange(32)); assert ss['tau_us']==8000
    z=np.load(BANK); assert z['F_high'].shape==z['F_low'].shape==(3,64,4,37,2,2)
    assert z['bank_label']=='eval' and z['tau_us']==8000
    assert np.allclose(EXTRA@C.transition(.1,8000,4000.),C.transition(.1,8000,10000.),atol=2e-15,rtol=0)
    np.testing.assert_allclose(PI@EXTRA,PI,atol=2e-15,rtol=0)
    b=z['blocks']; assert len(np.unique(b,axis=0))==64
    print('input hashes',H,flush=True)
    # Precompute exact pinned schedule hop indices once, reused for all laws.
    codes=np.empty(a.shape,np.uint32)
    for u in range(7):
        plan=C.encode(C.plan_for(u+1,False))
        codes[u]=plan[a[u],C.INDICES]
        print('pinned UID',u+1,'elapsed',round(time.monotonic()-t0,2),flush=True)
    np.testing.assert_array_equal(codes.shape,a.shape)
    rows=[]; errors={}
    for quality,split in MODELS:
        label=f'{quality}_{split}'; fs=z[f'F_{quality}']
        ia,ib=(np.arange(32),np.arange(32,64)) if split=='contiguous' else (np.arange(0,64,2),np.arange(1,64,2))
        assert len(np.intersect1d(ia,ib))==0 and len(np.union1d(ia,ib))==64
        for p in range(3):
            ka,e0=lut(fs[p,ia],10300+p); kb,e1=lut(fs[p,ib],10400+p)
            errors[f'{label}_phase{p+1}']=[e0,e1]
            for u in range(7):
                for m,policy in enumerate(POL):
                    for j in range(32):
                        d=metrics(ka,kb,codes[u,p,m,j]); rows.append({'law':label,'UID':u+1,'phase':p+1,'policy':policy,'initial_index':j,'initial_counter':int(C.TRUTH[j]),'offered_events':N,'adjacent_opportunities':N-1,**ratios(d)})
            del ka,kb
            print(label,'phase',p+1,'elapsed',round(time.monotonic()-t0,2),flush=True)
    total=aggregate(rows,['law','policy']); phase=aggregate(rows,['law','phase','policy']); conf=aggregate(rows,['law','UID','phase','policy'])
    vals={(x['law'],x['policy']):x for x in total}
    for quality,split in MODELS:
        key=f'{quality}_{split}'; np.testing.assert_allclose(vals[key,'B5-R']['marginal_ppm'],prediction[f'new_{quality}']['point_ppm'],atol=2e-9,rtol=1e-10)
    for quality in ('high',):
        for policy in POL:
            np.testing.assert_allclose(vals[f'{quality}_contiguous',policy]['marginal'],vals[f'{quality}_alternating',policy]['marginal'],atol=1e-15,rtol=1e-12)
    write_csv(HERE/'per_session.csv',rows); write_csv(HERE/'per_configuration.csv',conf); write_csv(HERE/'per_phase.csv',phase); write_csv(HERE/'figure_data.csv',total)
    contrasts=[]
    for law in sorted(set(x['law'] for x in total)):
        x,y=(vals[law,pol] for pol in ('B5-R','B2-M'))
        keys=['pair_ppm','marginal_ppm','conditional_next_miss','independent_pair_ppm','enrichment']
        d={k:{'B5-R':x[k], 'B2-M':y[k], 'difference_B5_minus_B2M':x[k]-y[k], 'ratio_B5_over_B2M':x[k]/y[k] if y[k] else np.nan} for k in keys}
        contrasts.append({'law':law,'metrics':d})
    # Report matched config comparison, not a test over fixed cases.
    wins={}
    for law in sorted(set(x['law'] for x in conf)):
        v={(q['UID'],q['phase'],q['policy']):q for q in conf if q['law']==law}
        wins[law]={k:sum(v[u,p,'B5-R'][k]<v[u,p,'B2-M'][k] for u in range(1,8) for p in range(1,4)) for k in ('pair_ppm','marginal_ppm','conditional_next_miss')}
    res=dict(primary=PRIMARY, input_hashes={str(k.relative_to(ROOT)):v for k,v in H.items()},outputs={str(p.name):sha(p) for p in [HERE/'per_session.csv',HERE/'per_configuration.csv',HERE/'per_phase.csv',HERE/'figure_data.csv']},
        identities='All direct LUT, state covariance, full-bank stationary B5 mean, and archive parity assertions passed', max_seq_kernel_abs_error=max(max(e)for e in errors.values()),lut_errors=errors,
        elapsed_s=time.monotonic()-t0,counts=dict(sessions_per_policy=7*3*32,events_per_policy=7*3*32*N,adjacent_positions_per_policy=7*3*32*(N-1)),summary=total, contrasts=contrasts,B5_lower_config_counts_out_of_21=wins)
    (HERE/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(json.dumps(contrasts,indent=2),flush=True)
