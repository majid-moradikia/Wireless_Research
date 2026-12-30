"""Independent arithmetic checks on completed Stage4 replay cases; no retuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from replay_stability import *
def main():
    groups=[p for p in HERE4.iterdir() if p.is_dir() and (p/'completed.json').is_file()]
    assert groups
    evalh=read_bank('eval','high');evall=read_bank('eval','low')
    np.testing.assert_array_equal(evalh['bits'],evall['bits'])
    z=held_strata()
    allbanks=[evalh['bits']]
    with np.load(OLDQ,allow_pickle=False) as old:allbanks+=[old['blocks'].reshape(-1,592)]
    for group in ('train1','train2','train3'):
        if bank_file(group).is_file():
            h=read_bank(group,'high');lo=read_bank(group,'low')
            np.testing.assert_array_equal(h['bits'],lo['bits']);allbanks.append(h['bits'])
    bits=np.concatenate(allbanks)
    assert len(np.unique(bits,axis=0))==len(bits)
    report=[]
    for p in groups:
        lock=lock_verify(p)
        factors=json.loads((p/'frozen_factor.json').read_text())
        meta=json.loads((p/'completed.json').read_text())
        assert all(sha(p/k)==v for k,v in meta['files'].items())
        raw=pd.read_csv(p/'calibration_cells.csv',float_precision='round_trip')
        first=raw.groupby('factor')[['frac36','changes']].mean().sort_index()
        target=raw[['uid','phase','target_frac36','target_changes']].drop_duplicates()[['target_frac36','target_changes']].mean().to_numpy()
        # Same matching priority with 12 decimal gap rounding; independent selection.
        opt=min(range(len(first)),key=lambda i:(round(abs(first.iloc[i,0]-target[0]),12),round(abs(first.iloc[i,1]-target[1]),12),-float(first.index[i])))
        assert factors['factor']==float(first.index[opt])
        with np.load(p/'schedules.npz') as f:active=f['active'];chosen=f['chosen']
        with np.load(p/'per_block_session_risk.npz') as f:r=f['risk_ppm']
        d=np.load(p/'history_block_contrasts.npz')
        np.testing.assert_allclose(d['risks'],r.mean(axis=(1,2)),rtol=1e-14,atol=1e-12)
        np.testing.assert_allclose(d['contrasts'],d['risks'][:,:,2:3,:]-d['risks'][:,:,:2,:],rtol=1e-14,atol=1e-12)
        a=r[0,:,:, :,2,:]-r[0,:,:, :,1,:]
        pair=pd.read_csv(p/'paired.csv',float_precision='round_trip').iloc[1]
        np.testing.assert_allclose(pair.delta_ppm,a.mean(),rtol=1e-13,atol=1e-12)
        ff=(active!=0).mean(axis=(-1,0,1,3))
        np.testing.assert_allclose(100*(ff[2]-ff[1]),pair.delta_frac36_pp,rtol=1e-13,atol=1e-12)
        # Independent scalar CSA#2 direct product for prespecified UID1/phase1/history0 and all 3.
        aa=int(S23['test_aa_hex'][1],16);mh=0.
        for k in range(3):
            ch=np.array([csa2_channels(aa,int(c),BANK[int(mm)],4) for c,mm in zip(INDICES[0],active[0,0,k,0])])
            for e,bank in enumerate((evalh,evall)):
                qq=bank['q'][0]
                prod=np.ones((N,64))
                for sl in range(4):prod*=qq[:,sl,ch[:,sl],z[0,:,sl]].T
                mean=prod.mean(axis=0)*1e6
                mh=max(mh,float(np.max(np.abs(mean-r[e,0,0,0,k]))))
                np.testing.assert_allclose(mean,r[e,0,0,0,k],rtol=2e-13,atol=1e-12)
        th=np.load(p/'chosen_plan_scores.npz',allow_pickle=False)['scores'][:,:,:,2,:,:]
        tab=pd.read_csv(p/'thresholds.csv')
        for row in tab.itertuples():
            tt=th[...,:W] if row.scope=='119_complete_windows' else th
            source=tt[0 if row.source_from=='train' else 1].ravel()
            dest=tt[2].ravel()
            select=np.ones(len(source),bool) if row.selection=='all' else (source>=50e-6)&(source<=150e-6)
            x,y=source[select],dest[select]
            assert row.n==len(x) and row.n_cross==np.sum((x<=EPS)!=(y<=EPS))
            assert row.n_pass_to_fail==np.sum((x<=EPS)&(y>EPS)) and row.n_fail_to_pass==np.sum((x>EPS)&(y<=EPS))
        report.append(dict(variant=p.name,schedule_hash_count=len(lock['entries']),calibration_grid_factor=factors['factor'],independent_scalar_6000_event_sessions=3,direct_products_evaluation_resolutions=2,max_direct_product_per_block_ppm_discrepancy=mh,all_pass=True))
        print('PASS',p.name,report[-1],flush=True)
    writej(HERE4/'qa_stage4_replay.json',dict(all_pass=True,groups=len(groups),disjoint_distinct_blocks=len(bits),all_path_hashes=32,all_support_labels=32*6000*4,checks=report))
if __name__=='__main__':main()
