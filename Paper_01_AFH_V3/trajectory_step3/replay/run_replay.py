#!/usr/bin/env python3
"""Step3 new trajectory-stratified DATA AFH policy replay.

Original Stage26 policy/IDs/cost matching; new train/held receiver block bank
and coarsened actual held external CTMC strata. No ACK, packet-count/hardware
claim, full-path waveform replay, or rare-event certification.
"""
import argparse,time,hashlib,json,csv
import pandas as pd
from scipy.stats import t as student_t
from common import *
KD=HERE.parent/'calibration'
def load_q(tau,folder):
    path=folder/f'Q_tau{tau}.npz'
    zz=np.load(path,allow_pickle=False)
    q=zz['Q']
    n=zz['n'];c=zz['counts'];bits=zz['blocks']
    assert q.shape==(2,3,B,4,37,6) and n.shape==q.shape and c.shape==q.shape
    assert (n>0).all() and (c>=0).all() and (c<=n).all()
    assert bits.shape==(2,B,592) and np.all((bits==0)|(bits==1))
    assert len(np.unique(bits.reshape(2*B,592),axis=0))==2*B
    # Calibration reports raw MLE, no fabricated floor/zero smoothing.
    np.testing.assert_allclose(q,c/n,atol=1e-15,rtol=1e-15)
    f=np.empty((*q.shape[:-1],2,2))
    for mode in range(2):
        for ph in range(3):f[mode,ph]=kernel_from_q(q[mode,ph],tau)
    if 'F' in zz.files:
        np.testing.assert_allclose(f,zz['F'],rtol=2e-13,atol=2e-15)
    print('Q loaded',path.name,q.shape,'n range',int(n.min()),int(n.max()),
          'max supplied F discrepancy',float(np.max(np.abs(f-zz['F']))) if 'F' in zz.files else None,flush=True)
    zz.close()
    return q,f,bits,sha(path)

def prep_pair(q):
    """q=(b,slot,k,z). For shared bit b, categorise each attempt by z*37+k.
    Left/right pair tables contain all 222^2 pairs with per-b products.
    """
    assert q.shape==(B,4,K,Z)
    flat=np.ascontiguousarray(q.transpose(0,1,3,2).reshape(B,4,K*Z))
    a=np.einsum('bi,bj->ijb',flat[:,0],flat[:,1],optimize=False).reshape((K*Z)**2,B)
    b=np.einsum('bi,bj->ijb',flat[:,2],flat[:,3],optimize=False).reshape((K*Z)**2,B)
    return a,b

def risk_session(ch,z,pair,q,check=False):
    """Mean conditional all-attempt failure across real held stratum tuple
    and entire independent eval bit-block bank; event-specific b integral.
    Group using base222^4 uint64 (not overflow-prone int32).
    """
    assert ch.shape==z.shape==(N,4)
    c=ch.astype(np.uint32)+37*z.astype(np.uint32)
    assert c.max()<222
    u=(c[:,0]*222+c[:,1]).astype(np.uint64)
    v=(c[:,2]*222+c[:,3]).astype(np.uint64)
    ec=u*222**2+v
    key,ix,count=np.unique(ec,return_inverse=True,return_counts=True)
    a,b=pair
    p=a[(key//222**2).astype(np.int64)]*b[(key%222**2).astype(np.int64)]
    # Keep every b's session mean for crossed-bank/history analysis.
    by_b=np.einsum('i,ib->b',count,p,optimize=False)/N
    held=p.mean(axis=1)[ix]
    # Fsum not necessary for a risk table, but nonnegative exact count
    # normalization and independent first-session product parity.
    np.testing.assert_allclose(by_b.mean(),held.mean(),rtol=1e-13,atol=1e-16)
    if check:
        ii=np.arange(0,N,17)
        direct=np.ones((len(ii),B))
        for s in range(4):direct*=q[:,s,ch[ii,s],z[ii,s]].T
        np.testing.assert_allclose(held[ii],direct.mean(axis=-1),rtol=1e-13,atol=1e-16)
        np.testing.assert_allclose(p[ix[ii]],direct,rtol=1e-13,atol=1e-16)
    assert 0<=held.min()<=held.max()<=1+2e-15
    return held,by_b,len(key)

def t_ci(v):
    v=np.asarray(v,float)
    assert v.shape==(32,)
    mu=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(J));half=float(student_t.ppf(.975,J-1)*se)
    return mu,mu-half,mu+half,se

def report(tau,rows,perb,train_eval,folder,factor,fit_time):
    z=pd.DataFrame(rows)
    assert len(z)==len(UIDS)*len(PHASES)*J*3
    assert not z.duplicated(['uid','phase','j','policy']).any()
    z.to_csv(folder/'sessions.csv',index=False,float_format='%.17g')
    # perb [u,phase,j,policy,B], all dimensions preserved.
    assert perb.shape==(7,3,J,3,B)
    assert np.isfinite(perb).all()
    # Ensure session rows agree with crossed B vector, not independent b draws.
    for r in z.itertuples(index=False):
        np.testing.assert_allclose(r.risk_ppm,perb[r.uid-1,r.phase-1,r.j,POLICIES.index(r.policy)].mean(),rtol=2e-13,atol=1e-12)
    np.savez_compressed(folder/'per_block_session_risk.npz',risk_ppm=perb,uid=UIDS,phase=PHASES,j=np.arange(J),
                        policies=np.array(POLICIES),eval_blocks=train_eval[1],tau_us=tau)
    # Each history means over 21 fixed links; no pseudo-rep across payloads.
    # d [comparator,history,block] retains crossed interaction for audit.
    history_b=perb.mean(axis=(0,1)) # [J,policy,B]
    contrast_b=np.stack([history_b[:,2,:]-history_b[:,i,:] for i in (0,1)])
    np.savez_compressed(folder/'history_block_contrasts.npz',risk_ppm=history_b,d_ppm=contrast_b,j=np.arange(J),
                        comparators=np.array(POLICIES[:2]),policies=np.array(POLICIES),eval_blocks=train_eval[1],tau_us=tau)
    hist=history_b.mean(axis=-1)
    summaries=[];deltas=[];br=[]
    for i,name in enumerate(POLICIES):
        g=z[z.policy==name]
        mu,lo,hi,se=t_ci(hist[:,i]);assert abs(mu-g.risk_ppm.mean())<1e-9
        summaries.append(dict(tau_us=tau,policy=name,factor=(factor if name=='B2-M' else 1.),risk_ppm=mu,lo_ppm=lo,hi_ppm=hi,se_history=se,
            risk_bank_sd_ppm=float(history_b[:,i].mean(axis=0).std(ddof=1)),fraction36=float(g.frac36.mean()),
            changes_per_min=float(g.changes.mean()),guard_holds=float(g.guard_holds.mean()),fallback_count=float(g.fallback_count.mean()),
            train_common_pass_pct=float(g.train_common_pass_pct.mean()),eval_common_pass_pct=float(g.eval_common_pass_pct.mean()),
            own_pass_pct=float(g.own_pass_pct.mean()),held_exceed_pct=float(g.held_exceed_pct.mean()),
            n_histories=J,n_links=21,n_frames=int(g.n_frames.sum()),n_complete=int(g.n_complete.sum())))
    for i,name in enumerate(POLICIES[:2]):
        d=contrast_b[i].mean(axis=-1);b5=hist[:,2];base=hist[:,i]
        mu,lo,hi,se=t_ci(d)
        f5=float(z[z.policy=='B5-R'].frac36.mean());fc=float(z[z.policy==name].frac36.mean())
        gap=f5-fc
        dd=perb[:,:,:,2,:].mean(axis=-1)-perb[:,:,:,i,:].mean(axis=-1)
        dlink=dd.mean(axis=-1)
        deltas.append(dict(tau_us=tau,comparison=f'B5-R minus {name}',delta_ppm=mu,lo_ppm=lo,hi_ppm=hi,se_history=se,
            paired_t_p=float(2*student_t.sf(abs(mu/se),J-1)) if se else float(1 if mu==0 else 0),
            b5r_ppm=float(b5.mean()),comparator_ppm=float(base.mean()),relative_reduction_pct=float(-100*mu/base.mean()) if base.mean()>0 else None,
            delta_frac36_pp=100*gap,match_within_1pp=abs(gap)<=.01,matched_comparator=(name=='B2-M'),
            delta_changes=float(z[z.policy=='B5-R'].changes.mean()-z[z.policy==name].changes.mean()),
            links_lower=int((dlink<0).sum()),links_tied=int((dlink==0).sum()),links_higher=int((dlink>0).sum())))
        for j in range(J):
            br.append(dict(tau_us=tau,j=j,comparator=name,delta_ppm=float(d[j]),b5r_ppm=float(b5[j]),comparator_ppm=float(base[j])))
    pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(deltas).to_csv(folder/'paired.csv',index=False,float_format='%.17g')
    pd.DataFrame(br).to_csv(folder/'paired_history_means.csv',index=False,float_format='%.17g')
    # Fixed-cell means allow descriptive sign heterogeneity.
    lk=z.groupby(['tau_us','uid','phase','policy'],as_index=False)[['risk_ppm','frac36','changes']].mean()
    lk.to_csv(folder/'per_link.csv',index=False,float_format='%.17g')
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)
    print(pd.DataFrame(deltas).to_string(index=False),flush=True)
    return summaries,deltas

def run_tau(tau,folder,kfolder):
    """Freeze train calibration, held schedules and hashes before held path evaluation."""
    tf=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
    q,f,bits,qhash=load_q(tau,kfolder)
    train_lut=[luts(f[0,i]) for i in range(3)]
    allcost=[];calrows=[]
    for u in UIDS:
        plan=plan_for(u,True);codes=encode(plan)
        for i,ph in enumerate(PHASES):
            ev=[s[codes] for s in train_lut[i]]
            ar=costs(*(scores(x,CAL) for x in ev));allcost.append(ar)
            for j,g in enumerate(GRID):
                calrows.append(dict(tau_us=tau,uid=int(u),phase=int(ph),factor=float(g),frac36=float(ar[0][j,0]),changes=float(ar[0][j,1]),
                         target_frac36=float(ar[1][0]),target_changes=float(ar[1][1])))
        print('train calibration CID',int(u),'tau',tau,'elapsed',round(time.monotonic()-tf,2),flush=True)
    sweep,target,factor=fit(allcost)
    pd.DataFrame(calrows).to_csv(folder/'calibration_cells.csv',index=False,float_format='%.17g')
    pd.DataFrame(dict(tau_us=tau,factor=GRID,frac36=sweep[:,0],changes=sweep[:,1])).to_csv(folder/'calibration.csv',index=False,float_format='%.17g')
    fit_time=time.monotonic()-tf
    fz=dict(tau_us=tau,factor=factor,target_fraction=float(target[0]),target_changes=float(target[1]),n_links=21,n_histories=32,
            calibration_sha256=sha(folder/'calibration.csv'),calibration_cells_sha256=sha(folder/'calibration_cells.csv'),Q_file_sha256=qhash,
            train_bits_sha256=arraysha(bits[0]),train_scores='mean over b after four-attempt product; ordered B5-R vs conditional RF reset B2',
            match_rule='Stage26 exact 100 factors, fraction-first, changes-second, largest factor, round absolute gaps 12 decimals')
    writej(folder/'frozen_factor.json',fz)
    print('FACTOR FROZEN',fz,'elapsed',fit_time,flush=True)
    # Persist full active schedule & decision arrays before generating paths.
    # axes uid,phase,policy,J,N/TICKS
    active=np.empty((7,3,3,J,N),np.uint8)
    ds={k:np.empty((7,3,3,J,120),dtype=np.uint8) for k in ('chosen','changed','held','fallback','passed','raw')}
    locks=[]
    for u in UIDS:
        plan=plan_for(u,False);codes=encode(plan)
        for i,ph in enumerate(PHASES):
            ev=[s[codes] for s in train_lut[i]]
            sch=schedule(*(scores(x,TRUTH) for x in ev),factor)
            for k,name in enumerate(POLICIES):
                a,d=sch[name]
                active[u-1,i,k]=a
                for field in ds:ds[field][u-1,i,k]=d[field]
                for j in range(J):locks.append(dict(tau_us=tau,uid=int(u),phase=int(ph),j=j,policy=name,sha256=arraysha(a[j]),
                        changes=int(d['changed'][j].sum()),frac36=float((a[j]!=0).mean()),fallback=int(d['fallback'][j].sum())))
        print('held schedules frozen CID',int(u),'tau',tau,'elapsed',round(time.monotonic()-tf,2),flush=True)
    np.savez_compressed(folder/'schedules.npz',active=active,**ds,uid=UIDS,phase=PHASES,policies=np.array(POLICIES),j=np.arange(J),tau_us=tau)
    writej(folder/'schedule_lock.json',dict(factor_sha256=sha(folder/'frozen_factor.json'),schedules_sha256=sha(folder/'schedules.npz'),entries=locks))
    schedule_time=time.monotonic()-tf
    print('SCHEDULES LOCKED',len(locks),'elapsed',schedule_time,flush=True)
    # No held CTMC draws or evaluation risk used for decisions before here.
    # Same original external RNG and exact continuous spans, reinterpreted
    # as a stationary path in shifted-support origin time.
    gold=pd.read_csv(ARCH/'traffic.csv',float_precision='round_trip')
    st=[];traffic_rows=[];path_data={}
    for j in range(J):
        span=exact_spans(tau,j)
        arch=gold[(gold.tau_us==tau)&(gold.j==j)].iloc[0]
        pathsha=arraysha(span.astype('<f8'))
        assert pathsha==arch.external_sha256,(tau,j)
        z,c,x,y=strata(span);st.append(z)
        path_data[f'spans_{j}']=span
        traffic_rows.append(dict(tau_us=tau,j=j,external_sha256=pathsha,
             original_external_path_sha_match=True,n_supports=4*N,**{f'n_z{h}':int((z==h).sum()) for h in range(6)},multijump_supports=int((c>1).sum()),
             total_support_jumps=int(c.sum()),n_start_on=int(x.sum()),n_end_on=int(y.sum())))
    st=np.stack(st)
    np.savez_compressed(folder/'held_paths_and_strata.npz',strata=st,**path_data)
    pd.DataFrame(traffic_rows).to_csv(folder/'traffic.csv',index=False)
    # Separate held Q bank evaluates risk/common diagnostics conditional on
    # b and support stratum. Training correlation LUT remains only a forecast.
    eval_lut=[luts(f[1,i]) for i in range(3)]
    pairs=[prep_pair(q[1,i]) for i in range(3)]
    perb=np.empty((7,3,J,3,B));rows=[];n_unique=0
    for u in UIDS:
        plan=plan_for(u,False);codes=encode(plan)
        for i,ph in enumerate(PHASES):
            for j in range(J):
                cache={}
                for k,name in enumerate(POLICIES):
                    a=active[u-1,i,k,j];ss=arraysha(a)
                    # Identical schedules same history and geometry reuse
                    # exactly the same conditional outcomes and metrics.
                    if ss not in cache:
                        ch=plan[a,INDICES[j]]
                        ecode=codes[a,INDICES[j]]
                        risk,byb,nu=risk_session(ch,st[j],pairs[i],q[1,i],check=(u==1 and j==0))
                        rtrain=train_lut[i][1][ecode]
                        rval=eval_lut[i][1][ecode]
                        heldwin=window_mean(risk);trwin=window_mean(rtrain);evwin=window_mean(rval)
                        stat=dict(risk_ppm=float(risk.mean()*1e6),train_model_ppm=float(rtrain.mean()*1e6),
                           eval_model_ppm=float(rval.mean()*1e6),train_common_pass_pct=float((trwin<=EPS).mean()*100),
                           eval_common_pass_pct=float((evwin<=EPS).mean()*100),held_exceed_pct=float((heldwin>EPS).mean()*100),unique_held_tuples=nu,
                           avg_train_overshoot_ppm=float(np.maximum(trwin-EPS,0).mean()*1e6),
                           avg_eval_overshoot_ppm=float(np.maximum(evwin-EPS,0).mean()*1e6),
                           avg_held_overshoot_ppm=float(np.maximum(heldwin-EPS,0).mean()*1e6))
                        cache[ss]=(stat,byb*1e6)
                        n_unique+=nu
                    stat,byb=cache[ss]
                    perb[u-1,i,j,k]=byb
                    row=dict(tau_us=tau,uid=int(u),phase=int(ph),j=j,c0=int(TRUTH[j]),policy=name,
                             factor=factor if name=='B2-M' else 1.,schedule_sha256=ss,frac36=float((a!=0).mean()),n_frames=N,n_complete=W,
                             changes=int(ds['changed'][u-1,i,k,j].sum()),guard_holds=int(ds['held'][u-1,i,k,j].sum()),
                             fallback_count=int(ds['fallback'][u-1,i,k,j].sum()),
                             own_pass_pct=float(ds['passed'][u-1,i,k,j,:W].mean()*100),external_sha256=traffic_rows[j]['external_sha256'],
                             **stat)
                    rows.append(row)
            print('held evaluated UID',int(u),'phase',int(ph),'tau',tau,'elapsed',round(time.monotonic()-tf,2),flush=True)
    sums,delta=report(tau,rows,perb,bits,folder,factor,fit_time)
    meta=dict(tau_us=tau,q_sha256=qhash,train_bits_sha256=arraysha(bits[0]),eval_bits_sha256=arraysha(bits[1]),n_blocks=B,n_histories=J,
             n_links=21,n_payload_per_session=N,n_primary_sessions=len(rows),path_sha_matches=32,unique_tuple_evaluations=n_unique,
             calibration_time_s=fit_time,freeze_time_s=schedule_time,elapsed_s=time.monotonic()-tf,
             risk_definition='conditional on actual 6-stratum labels, average held empirical q products over shared eval b. Integrated within-stratum paths and receiver noise; not exact path-specific waveform or packet count.',
             inference='pointwise two-sided t interval over 32 paired history averages conditional on finite calibrated banks; separate crossed-bank sensitivity retained; no independent event replicates.',
             original_protocol='Stage26 exact schedule inputs, lag/guard/grid/IDs/candidate map bank and external path seed; shifted origin +5us DATA compared to archive, no ACK.',
             files={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name!='completed.json'})
    writej(folder/'completed.json',meta)
    print('COMPLETE',tau,meta,flush=True)
    return sums,delta

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--taus',nargs='+',type=int,default=list(TAUS))
    ap.add_argument('--kdir',type=Path,default=KD)
    ap.add_argument('--wait',action='store_true',help='wait for per-tau Q files before starting')
    a=ap.parse_args()
    for tau in a.taus:
        folder=HERE/f'tau{tau}'
        if (folder/'completed.json').exists():
            print('completed existing',tau,flush=True);continue
        qfile=a.kdir/f'Q_tau{tau}.npz'
        if a.wait:
            while not qfile.exists():time.sleep(5)
            # Q archive written directly; wait a short time for ZIP close.
            time.sleep(3)
        run_tau(tau,folder,a.kdir)
    # Across completed tau outputs aggregate pointwise summaries and paired
    # long-minus-short only if corresponding histories present.
    p=[];s=[]
    for tau in TAUS:
        folder=HERE/f'tau{tau}'
        if (folder/'completed.json').exists():
            p.append(pd.read_csv(folder/'paired.csv'));s.append(pd.read_csv(folder/'summary.csv'))
    if p:
        pd.concat(p,ignore_index=True).to_csv(HERE/'paired_all_taus.csv',index=False,float_format='%.17g')
        pd.concat(s,ignore_index=True).to_csv(HERE/'summary_all_taus.csv',index=False,float_format='%.17g')
    if all((HERE/f'tau{tau}'/'completed.json').exists() for tau in (8000,250)):
        a=np.load(HERE/'tau8000/history_block_contrasts.npz');b=np.load(HERE/'tau250/history_block_contrasts.npz')
        np.testing.assert_array_equal(a['eval_blocks'],b['eval_blocks'])
        diff=(a['d_ppm']-b['d_ppm']).mean(axis=-1)
        out=[]
        for i,name in enumerate(POLICIES[:2]):
            mu,lo,hi,se=t_ci(diff[i]);out.append(dict(comparator=name,contrast='8000 minus 250 difference of policy differences',delta_ppm=mu,
                    lo_ppm=lo,hi_ppm=hi,se_history=se))
        pd.DataFrame(out).to_csv(HERE/'paired_persistence_interaction.csv',index=False,float_format='%.17g')
if __name__=='__main__':main()
