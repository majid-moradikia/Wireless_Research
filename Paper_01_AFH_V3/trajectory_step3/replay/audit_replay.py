#!/usr/bin/env python3
"""Independent read-only check of completed replay: locks, strata, raw products,
matching, aggregate paired inference. Original archive comparisons descriptive.
"""
import json
import pandas as pd
from common import *
from scipy.stats import t as student_t
def main():
    meta=[];all_pair=[];all_sum=[]
    # cache 7 carefully checked pinned hop plans once, re-use every tau
    plans=[plan_for(u,False) for u in UIDS]
    gold=pd.read_csv(ARCH/'traffic.csv',float_precision='round_trip')
    old=pd.read_csv(ARCH/'paired.csv',float_precision='round_trip')
    pairsout=[]
    for tau in TAUS:
        fo=HERE/f'tau{tau}'
        comp=json.loads((fo/'completed.json').read_text())
        for rel,h in comp['files'].items():assert sha(fo/rel)==h,rel
        lock=json.loads((fo/'schedule_lock.json').read_text())
        assert sha(fo/'schedules.npz')==lock['schedules_sha256']
        assert sha(fo/'frozen_factor.json')==lock['factor_sha256']
        fact=json.loads((fo/'frozen_factor.json').read_text())
        cv=pd.read_csv(fo/'calibration.csv',float_precision='round_trip')
        cell=pd.read_csv(fo/'calibration_cells.csv',float_precision='round_trip')
        assert len(cv)==100 and len(cell)==2100
        curve=cell.groupby('factor')[['frac36','changes']].mean().to_numpy()
        np.testing.assert_allclose(curve,cv[['frac36','changes']].to_numpy(),atol=1e-12,rtol=1e-12)
        target=cell.groupby(['uid','phase'])[['target_frac36','target_changes']].first().mean().to_numpy()
        np.testing.assert_allclose(target,[fact['target_fraction'],fact['target_changes']],atol=1e-12,rtol=1e-12)
        pick=min(range(100),key=lambda i:(round(abs(curve[i,0]-target[0]),12),round(abs(curve[i,1]-target[1]),12),-GRID[i]))
        assert fact['factor']==GRID[pick]
        sch=np.load(fo/'schedules.npz',allow_pickle=False);act=sch['active']
        np.testing.assert_array_equal(act[...,5::50],sch['chosen'])
        np.testing.assert_array_equal((act[...,1:]!=act[...,:-1]).sum(axis=-1),sch['changed'].sum(axis=-1))
        assert np.all(act[...,:5]==0)
        lock_dict={(x['uid'],x['phase'],x['j'],x['policy']):x for x in lock['entries']}
        assert len(lock_dict)==2016
        nlock=0
        for u in range(7):
            for ph in range(3):
                for k,name in enumerate(POLICIES):
                    for j in range(32):
                        x=lock_dict[u+1,ph+1,j,name]
                        assert arraysha(act[u,ph,k,j])==x['sha256']
                        assert int(sch['changed'][u,ph,k,j].sum())==x['changes']
                        assert np.isclose((act[u,ph,k,j]!=0).mean(),x['frac36'],atol=1e-15,rtol=0)
                        assert int(sch['fallback'][u,ph,k,j].sum())==x['fallback']
                        nlock+=1
        # Raw continuous boundary classification checked by an alternative
        # searchsorted on support beginning and ending (with ON start separately).
        data=np.load(fo/'held_paths_and_strata.npz',allow_pickle=False)
        z=data['strata'];assert z.shape==(32,N,4)
        t0=np.arange(N)[:,None]*10000+np.arange(4)*1000
        t1=t0+570
        for j in range(32):
            a=data[f'spans_{j}'];g=gold[(gold.tau_us==tau)&(gold.j==j)].iloc[0]
            assert arraysha(a.astype('<f8'))==g.external_sha256
            # Independent classify from counting ON starts and ends.
            def state(t):
                no=np.searchsorted(a[:,0],t,side='right');nf=np.searchsorted(a[:,1],t,side='right')
                return no-nf
            x=state(t0);y=state(t1)
            no=np.searchsorted(a[:,0],t1,side='right')-np.searchsorted(a[:,0],t0,side='right')
            nf=np.searchsorted(a[:,1],t1,side='right')-np.searchsorted(a[:,1],t0,side='right')
            cnt=no+nf
            zz=np.where(cnt>0,2+2*x+y,x)
            np.testing.assert_array_equal(zz,z[j])
        qfile=HERE.parent/'calibration'/f'Q_tau{tau}.npz'
        assert sha(qfile)==fact['Q_file_sha256']
        q=np.load(qfile,allow_pickle=False)['Q'][1]
        per=np.load(fo/'per_block_session_risk.npz',allow_pickle=False)['risk_ppm']
        h=np.load(fo/'history_block_contrasts.npz',allow_pickle=False)
        # Independently re-evaluate one predetermined start per (uid,phase)
        # and all three policies, 63 full held sessions per tau. Include wrap.
        raw_checks=0;maxerror=0
        for u in range(7):
            for ph in range(3):
                j=(11*u+17*ph+31)%32
                for k in range(3):
                    ch=plans[u][act[u,ph,k,j],INDICES[j]]
                    # No LUT/pair grouping or cache: direct per-bit empirical
                    # product for each of 6000 actual held strata.
                    a=np.ones((N,B))
                    for sl in range(4):
                        a*=q[ph][:,sl,ch[:,sl],z[j,:,sl]].T
                    v=a.mean(axis=0)*1e6
                    np.testing.assert_allclose(v,per[u,ph,j,k],rtol=1e-13,atol=2e-11)
                    maxerror=max(maxerror,float(np.max(np.abs(v-per[u,ph,j,k]))))
                    raw_checks+=1
        # Independently recompute history-level paired contrast t intervals.
        histories=per.mean(axis=(0,1))
        np.testing.assert_allclose(histories,h['risk_ppm'],atol=2e-12,rtol=1e-13)
        delta=np.stack([histories[:,2]-histories[:,i] for i in [0,1]])
        np.testing.assert_allclose(delta,h['d_ppm'],atol=2e-12,rtol=1e-13)
        d=delta.mean(axis=-1);p=pd.read_csv(fo/'paired.csv',float_precision='round_trip');s=pd.read_csv(fo/'summary.csv',float_precision='round_trip')
        for i,c in enumerate(POLICIES[:2]):
            ar=d[i];mu=ar.mean();se=ar.std(ddof=1)/np.sqrt(32);h95=float(student_t.ppf(.975,31))*se
            r=p[p.comparison==f'B5-R minus {c}'].iloc[0]
            np.testing.assert_allclose([mu,mu-h95,mu+h95],r[['delta_ppm','lo_ppm','hi_ppm']].to_numpy(float),atol=1e-12,rtol=1e-12)
            g=old[(old.tau_us==tau)&(old.comparator==c)].iloc[0]
            pairsout.append(dict(tau_us=tau,comparator=c,old_delta_ppm=g.delta_ppm,old_lo_ppm=g.lo_ppm,old_hi_ppm=g.hi_ppm,
                  new_delta_ppm=mu,new_lo_ppm=mu-h95,new_hi_ppm=mu+h95,
                  old_cost_gap_pp=g.delta_frac36_pp,new_cost_gap_pp=r.delta_frac36_pp,
                  caveat='descriptive comparison of different receiver/bit/held-stratum model; no same-path outcome delta test'))
        all_pair.append(p);all_sum.append(s)
        meta.append(dict(tau_us=tau,locked_schedule_hashes=nlock,all_32_saved_raw_external_paths_match_archive=True,
            independently_reclassified_supports=int(z.size),direct_product_session_checks=raw_checks,
            max_direct_product_per_block_ppm_error=maxerror,fit_factor=fact['factor'],matches_original_tie_rule=True))
        print(meta[-1],flush=True)
    pd.DataFrame(pairsout).to_csv(HERE/'historical_new_descriptive.csv',index=False,float_format='%.17g')
    # Original prespecified Holm family: the primary 8ms and exploratory .25
    # matched contrasts only; 2ms newly rerun is a descriptive anchor here.
    f=pd.concat(all_pair,ignore_index=True);g=f[(f.comparison=='B5-R minus B2-M') & f.tau_us.isin([250,8000])].copy()
    g=g.sort_values('paired_t_p');g['holm_p']=np.maximum.accumulate(np.minimum(1,g.paired_t_p.to_numpy()*np.arange(len(g),0,-1)))
    g['inference_scope']='history-only, conditional on frozen finite calibration banks; not full calibration uncertainty'
    g[['tau_us','comparison','paired_t_p','holm_p','inference_scope']].to_csv(HERE/'history_only_holm.csv',index=False,float_format='%.17g')
    writej(HERE/'audit_replay.json',meta)
    print('PASS complete replay audit',flush=True)
if __name__=='__main__':main()
