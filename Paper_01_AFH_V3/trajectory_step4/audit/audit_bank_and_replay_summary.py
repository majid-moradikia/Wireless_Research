"""Lightweight independent Stage4 bank and completed-replay audit.
No heavy raw waveform resampling or stationary LUT computations.
"""
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CAL=HERE.parent/'calibration'
REP=HERE.parent/'replay'
BANKS={'eval':(0,64),'train1':(1,32),'train2':(2,32),'train3':(3,32)}
P=0.1; TAU=8000; N=6000; W=119; NB=64
POL=['B2-A','B2-M','B5-R']; SEED=98261234
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def j(p):return json.loads(Path(p).read_text())
def trans(dt):
    pi=np.array([1-P,P]);return pi+(np.eye(2)-pi)*math.exp(-dt/TAU)

def exact_weights():
    # Independent atom probability plus exact continuous dynamic endpoint mass,
    # then 430us chronological CTMC continuation.
    p=trans(570);g=trans(430)
    w=np.zeros((2,6,2))
    for x in (0,1):
        a=math.exp(-[P,1-P][x]*570/TAU)
        w[x,x]=a*g[x]
        for y in (0,1):
            w[x,2+2*x+y]=(p[x,y]-(a if y==x else 0))*g[y]
    assert np.all(w>=0)
    np.testing.assert_allclose(w.sum(1),trans(1000),atol=2e-15)
    return w

def audit_bank(name):
    bid,nb=BANKS[name]
    qp=CAL/f'Q_{name}_tau8000.npz'; ap=CAL/f'atom_{name}.npz'; dp=CAL/f'dynamic_{name}_tau8000.npz'
    meta=j(CAL/f'metadata_{name}.json')
    for fn,h in meta['file_hashes'].items():
        assert sha(CAL/fn)==h
    for fp,h in meta['source_hashes'].items():
        assert sha(ROOT/fp)==h
    q=np.load(qp,allow_pickle=False);a=np.load(ap,allow_pickle=False);d=np.load(dp,allow_pickle=False)
    bits=q['blocks'];active=q['active'];ae=a['errors'];de=d['errors_active'];rawjump=d['jumps']
    assert bits.shape==(nb,592) and np.all((bits==0)|(bits==1))
    chk=np.stack([np.random.default_rng(np.random.SeedSequence([SEED,1,bid,i])).integers(0,2,592,dtype=np.uint8) for i in range(nb)])
    np.testing.assert_array_equal(chk,bits)
    np.testing.assert_array_equal(a['blocks'],bits);np.testing.assert_array_equal(d['blocks'],bits)
    assert int(q['bank_id'])==bid and int(q['master_seed'])==SEED
    assert meta['atom_high']==256 and meta['dynamic_high']==64 and meta['atom_low']==64 and meta['dynamic_low']==16
    assert q['atom_file_sha256']==sha(ap) and q['dynamic_file_sha256']==sha(dp)
    assert ae.shape==(3,nb,4,37,2,256)
    assert de.shape==(3,nb,4,37,4,64)
    np.testing.assert_array_equal(ae[:,:,:,~active,0,:],ae[:,:,:,~active,1,:])
    np.testing.assert_array_equal(q['phase_quarters'],np.array([1,2,3]))
    np.testing.assert_array_equal(d['active'],active)
    assert rawjump.shape[:4]==(nb,4,4,64)
    assert np.all((rawjump>0)&(rawjump<=570)|np.isinf(rawjump))
    assert np.all(np.where(np.isfinite(rawjump[...,1:]),rawjump[...,1:]>rawjump[...,:-1],True))
    assert np.all(rawjump[...,1:]>=rawjump[...,:-1])
    jumps=np.isfinite(rawjump).sum(-1)
    assert np.all(jumps>=1)
    for z in range(4):
        x,y=divmod(z,2)
        assert np.all((x+jumps[:,:,z])%2==y)
    w=exact_weights()
    np.testing.assert_allclose(q['C'],w,rtol=1e-10,atol=5e-15)
    np.testing.assert_allclose(q['P'],trans(1000),rtol=1e-12,atol=5e-15)
    counts=[];stats={}
    for label,na,nd in [('high',256,64),('low',64,16)]:
        c=np.concatenate((ae[...,:na].sum(-1),de[...,:nd].sum(-1)),axis=-1)
        n=np.zeros_like(c);n[...,:2]=na;n[...,2:]=nd
        c[...,~active,:]=np.broadcast_to(c[...,~active,0,None],c[...,~active,:].shape)
        n[...,~active,:]=na
        np.testing.assert_array_equal(c,q['counts_'+label]);np.testing.assert_array_equal(n,q['n_'+label])
        eps=c/n
        np.testing.assert_array_equal(eps,q['Q_'+label])
        f=np.einsum('...z,xzy->...xy',eps,w,optimize=False)
        np.testing.assert_allclose(f,q['F_'+label],rtol=2e-11,atol=5e-15)
        assert np.min(f)>=0 and np.max(f-trans(1000))<2e-15 and np.max(f.sum(-1))<=1+2e-15
        counts.append((c,n))
        stats[label]=dict(q_cells=int(c.size),matrix_cells=int(f.size//4),
                          atom_off_zero_pct=float((c[...,0]==0).mean()*100),
                          dyn_coupled_zero_pct=float((c[...,active,2:]==0).mean()*100),
                          F_min=float(f.min()),max_stage_F_minus_p=float(np.max(f-trans(1000))),
                          max_F_diff=float(np.max(np.abs(f-q['F_'+label]))))
    assert np.all(counts[1][0]<=counts[0][0])
    assert np.all(counts[0][0]-counts[1][0] <= counts[0][1]-counts[1][1])
    atom_role=3 if name=='eval' else 4
    assert meta['seed_roles']['atoms']==f'[MASTER,{atom_role},bank_id,block,slot,0,0]'
    # Role key uniqueness across actual source types/blocks/slots/strata.
    keys={(SEED,1,bid,i) for i in range(nb)}
    keys|={(SEED,atom_role,bid,i,s,0,0) for i in range(nb) for s in range(4)}
    keys|={(SEED,r,bid,i,s,TAU,z) for i in range(nb) for s in range(4) for z in range(2,6) for r in (2,3)}
    assert len(keys)==nb+4*nb+2*nb*4*4
    return dict(bank=name,block_count=nb,atom_draws=nb*4*256,
                dynamic_trials=nb*4*4*64,source_and_data_hashes=True,
                nested_prefix_raw_counts_exact=True,aliased_cells_exact=True,
                raw_continuous_path_endpoints_exact=True,seed_key_unique_count=len(keys),
                stats=stats),bits,keys

def comp(data,p):
    for k,v in data.items():
        np.testing.assert_allclose(float(p[k]),v,rtol=2e-12,atol=2e-10)

def audit_replay(folder):
    lock=j(folder/'schedule_lock.json'); complete=j(folder/'completed.json')
    factor=j(folder/'frozen_factor.json')
    assert lock['schedules_sha256']==sha(folder/'schedules.npz')
    assert lock['factor_sha256']==sha(folder/'frozen_factor.json')
    assert complete['schedule_lock_sha256']==sha(folder/'schedule_lock.json')
    for fn,h in complete['files'].items(): assert sha(folder/fn)==h
    group=complete['group']; mode=complete['resolution']
    trainp=ROOT/'trajectory_step3/calibration/Q_tau8000.npz' if group=='old' else CAL/f'Q_{group}_tau8000.npz'
    assert complete['train_Q_sha256']==sha(trainp)==factor['Q_file_sha256']
    assert complete['eval_Q_sha256']==sha(CAL/'Q_eval_tau8000.npz')
    assert complete['source_path_strata_sha256']==sha(ROOT/'trajectory_step3/replay/tau8000/held_paths_and_strata.npz')
    qtrain=np.load(trainp,allow_pickle=False)
    bits=qtrain['blocks'][0] if group=='old' else qtrain['blocks']
    assert factor['train_bits_sha256']==ah(bits)
    evbits=np.load(CAL/'Q_eval_tau8000.npz',allow_pickle=False)['blocks']
    assert complete['eval_bits_sha256']==ah(evbits)
    assert len(np.unique(np.concatenate((bits,evbits)),axis=0))==len(bits)+len(evbits)
    # Aggregate all training-only factor cells and reproduce exact tie rule.
    tab=pd.read_csv(folder/'calibration_cells.csv',float_precision='round_trip')
    cur=pd.read_csv(folder/'calibration.csv',float_precision='round_trip')
    assert len(tab)==21*100 and len(cur)==100
    agg=tab.groupby('factor',sort=True)
    sweep=agg[['frac36','changes']].mean().to_numpy()
    tar=np.array([float(tab.target_frac36.mean()),float(tab.target_changes.mean())])
    grid=agg.size().index.to_numpy()
    np.testing.assert_array_equal(grid,np.arange(1,101)/100)
    np.testing.assert_allclose(sweep,cur[['frac36','changes']],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(tar,[factor['target_fraction'],factor['target_changes']],rtol=1e-13,atol=1e-13)
    want=min(range(100),key=lambda i:(round(abs(sweep[i,0]-tar[0]),12),
                  round(abs(sweep[i,1]-tar[1]),12),-grid[i]))
    assert factor['factor']==grid[want]
    z=np.load(folder/'schedules.npz',allow_pickle=False)
    A=z['active'];ch=z['chosen']
    assert A.shape==(7,3,3,32,6000);assert ch.shape==(7,3,3,32,120)
    assert np.all(A[...,:5]==0)
    np.testing.assert_array_equal(A[...,5::50],ch)
    assert np.all(A<38)
    for r in lock['entries']:
        u=r['uid']-1;p=r['phase']-1;k=POL.index(r['policy']);h=r['j']
        a=A[u,p,k,h]
        assert ah(a)==r['sha256']
        assert np.sum(a[1:]!=a[:-1])==r['changes']
        assert (a!=0).mean()==r['frac36']
    assert len(lock['entries'])==2016
    s=pd.read_csv(folder/'sessions.csv',float_precision='round_trip')
    v=pd.read_csv(folder/'summary.csv',float_precision='round_trip')
    pair=pd.read_csv(folder/'paired.csv',float_precision='round_trip')
    assert len(s)==2016 and len(pair)==2 and len(v)==3
    assert not s.duplicated(['uid','phase','policy','j']).any()
    pb=np.load(folder/'per_block_session_risk.npz',allow_pickle=False)
    perb=pb['risk_ppm']; b=np.load(folder/'history_block_contrasts.npz',allow_pickle=False)
    assert perb.shape==(2,7,3,32,3,NB)
    np.testing.assert_array_equal(pb['eval_blocks'],evbits)
    hh=perb.mean((1,2)); diff=hh[:,:,2:]-hh[:,:,:2]
    np.testing.assert_allclose(hh,b['risks'],rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose(diff,b['contrasts'],rtol=1e-13,atol=1e-12)
    for r in s.itertuples():
        u=r.uid-1;p=r.phase-1;h=r.j;k=POL.index(r.policy)
        assert ah(A[u,p,k,h])==r.schedule_sha256
        assert np.isclose(r.risk_ppm,perb[0,u,p,h,k].mean(),rtol=2e-13,atol=2e-12)
        assert np.isclose(r.risk_low_ppm,perb[1,u,p,h,k].mean(),rtol=2e-13,atol=2e-12)
        assert np.isclose(r.frac36,(A[u,p,k,h]!=0).mean(),rtol=1e-13,atol=1e-14)
        assert r.changes==np.sum(np.diff(A[u,p,k,h])!=0)
    out=[]
    crit=float(t.ppf(.975,31))
    for i,cname in enumerate(POL[:2]):
        r=pair[pair.comparison==f'B5-R minus {cname}'].iloc[0]
        h=diff[0,:,i,:].mean(1); bmean=diff[0,:,i,:].mean(0)
        mean=float(diff[0,:,i,:].mean())
        sh=h.std(ddof=1)/np.sqrt(32);sb=bmean.std(ddof=1)/np.sqrt(NB)
        w=crit*np.hypot(sh,sb)
        # Independently verify exact finite schedule matching and switch costs.
        frac5=A[:,:,2]!=0;fraci=A[:,:,i]!=0
        gap=100*(float(frac5.mean())-float(fraci.mean()))
        switches=np.sum(A[...,1:]!=A[...,:-1],axis=-1)
        chgap=float(switches[:,:,2].mean()-switches[:,:,i].mean())
        comp(dict(delta_ppm=mean,b5r_ppm=float(hh[0,:,2,:].mean()),comparator_ppm=float(hh[0,:,i,:].mean()),delta_frac36_pp=gap,
                  delta_changes=chgap,history_se_ppm=float(sh),bank_se_ppm=float(sb),
                  crossed_sensitivity_lo_ppm=mean-w,crossed_sensitivity_hi_ppm=mean+w,
                  eval_low_delta_ppm=float(diff[1,:,i,:].mean()),
                  paired_resolution_shift_ppm=float((diff[0,:,i,:]-diff[1,:,i,:]).mean())),r)
        assert bool(r.match_within_1pp)==(abs(gap)<=1)
        out.append(dict(group=group,resolution=mode,comparison=cname,delta_ppm=mean,
                        match_gap_pp=gap,match_within_1pp=abs(gap)<=1,delta_changes=chgap,
                        crossed_lo_ppm=mean-w,crossed_hi_ppm=mean+w,eval_low_delta_ppm=float(diff[1,:,i,:].mean())))
    # Threshold reclassification for selected B5-R maps on complete vs full.
    sc=np.load(folder/'chosen_plan_scores.npz',allow_pickle=False)['scores'][:,:,:,2,:,:]
    th=pd.read_csv(folder/'thresholds.csv',float_precision='round_trip')
    assert sc.shape==(3,7,3,32,120)
    for r in th.itertuples():
        n=119 if r.scope=='119_complete_windows' else 120
        a=sc[{'train':0,'eval_low':1}[r.source_from],...,:n].ravel()
        y=sc[2,...,:n].ravel()
        sel=np.ones(len(a),bool) if r.selection=='all' else (a>=50e-6)&(a<=150e-6)
        a,y=a[sel],y[sel]
        assert r.n==len(a)
        assert r.n_cross==np.sum((a<=1e-4)!=(y<=1e-4))
        assert r.n_pass_to_fail==np.sum((a<=1e-4)&(y>1e-4))
        assert r.n_fail_to_pass==np.sum((a>1e-4)&(y<=1e-4))
    return dict(group=group,resolution=mode,all_2016_schedules_hash_factor_switch_counts=True,
                all_2016_session_bank_mean_risks_checked=True,
                threshold_transition_counts_checked=len(th),paired=out)

def main():
    banks=[];bits=[];keys=set()
    old=ROOT/'trajectory_step3/calibration/Q_tau8000.npz'
    oldb=np.load(old,allow_pickle=False)['blocks'].reshape(-1,592)
    for b in BANKS:
        if not (CAL/f'metadata_{b}.json').is_file():continue
        info,bd,kk=audit_bank(b)
        assert not keys.intersection(kk);keys|=kk;bits.append(bd)
        banks.append(info);print('BANK PASS',b,flush=True)
    bb=np.vstack([oldb]+bits)
    assert len(np.unique(bb,axis=0))==len(bb)
    groups=[]
    for f in sorted(REP.iterdir()):
        if (f/'completed.json').is_file():
            groups.append(audit_replay(f));print('GROUP PASS',f.name,flush=True)
    res_pairs=[]
    for group in ('train1','train2','train3'):
        ph=REP/(group+'_high');pl=REP/(group+'_low')
        if not ((ph/'completed.json').is_file() and (pl/'completed.json').is_file()):continue
        za=np.load(ph/'schedules.npz',allow_pickle=False);zb=np.load(pl/'schedules.npz',allow_pickle=False)
        aa,bb0=za['active'],zb['active'];cc,dd=za['chosen'],zb['chosen']
        hh=np.load(ph/'history_block_contrasts.npz',allow_pickle=False)
        ll=np.load(pl/'history_block_contrasts.npz',allow_pickle=False)
        np.testing.assert_array_equal(hh['eval_blocks'],ll['eval_blocks'])
        shifts=hh['risks'][0]-ll['risks'][0] # common HIGH eval, high minus low training
        d=hh['contrasts'][0,:,1]-ll['contrasts'][0,:,1]
        mu=d.mean();se=np.hypot(d.mean(1).std(ddof=1)/np.sqrt(32),d.mean(0).std(ddof=1)/np.sqrt(NB));half=t.ppf(.975,31)*se
        res_pairs.append(dict(train_group=group,policy=dict((POL[k],dict(active_map_disagree_pct=float((aa[:,:,k]!=bb0[:,:,k]).mean()*100),
                  chosen_tick_disagree_pct=float((cc[:,:,k]!=dd[:,:,k]).mean()*100),risk_train_high_minus_low_ppm=float(shifts[:,k,:].mean())))
                  for k in range(3)),matched_delta_train_high_minus_low_ppm=float(mu),
                  approximate_crossed_sensitivity=[float(mu-half),float(mu+half)]))
    report=dict(banks=banks,all_distinct_new_and_stage3_blocks=len(bb),
                all_distinct_new_seed_keys=len(keys),within_train_resolution_pairs=res_pairs,
                groups=groups,complete_banks=len(banks),complete_replay_groups=len(groups),
                note='all available completed groups only; no claim for unfinished jobs')
    (HERE/'audit_completed_banks_and_replays.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS',len(banks),'banks,',len(groups),'replay groups, unique blocks',len(bb))
if __name__=='__main__':main()
