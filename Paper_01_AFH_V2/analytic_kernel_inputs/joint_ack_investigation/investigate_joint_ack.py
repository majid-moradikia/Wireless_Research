#!/usr/bin/env python3
"""Original joint bridge-kernel decomposition and ACK-sensitivity audit.

Uses original 512-path external / collocated bridge calibration plus archived
nominal PHY, both original PER curves; exact recursion DEFINED BY that sampled
kernel, not exact integration of the population joint occupation law.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
INPUT=HERE.parent
sys.path.insert(0,str(INPUT/'bridge_calibration_investigation'))
sys.path.insert(0,str(INPUT/'correlation_investigation'))
from investigate_bridge_calibration import bridges, read_csv, SEED
from investigate_correlation import horizon, describe

PPM=1e6
STATES=list(product((0,1),repeat=2))
PI=np.kron([.9,.1],[.9,.1]); NZ=4
MAPS={'all37':tuple(range(37)),
      'K36_exclude1':tuple(k for k in range(37) if k!=1),
      'K36_exclude2':tuple(k for k in range(37) if k!=2),
      'K36_exclude36':tuple(k for k in range(37) if k!=36)}
STARTS=(1000,57344)
# Archive from pinned results/reference/tables/20_selections.csv, Markov score.
ARCHIVE={
('external_only','all37'):(9.863268000120858e-08,.007774161397859044),
('external_only','K36_exclude1'):(8.202001927735941e-08,.007832029569233108),
('external_only','K36_exclude2'):(7.345037267828073e-08,.008045516710039584),
('external_only','K36_exclude36'):(8.083280072369915e-08,.0057933957044575225),
('combined_nominal','all37'):(9.863268000120858e-08,.051098206187341705),
('combined_nominal','K36_exclude1'):(8.202001927735941e-08,.04830437013796032),
('combined_nominal','K36_exclude2'):(7.345037267828073e-08,.052960247114679816),
('combined_nominal','K36_exclude36'):(8.083280072369915e-08,.040915030935152814),
}


def write_csv(name,rows):
    pd.DataFrame(rows).to_csv(HERE/name,index=False)


def joint_paths(cfg,n=512):
    x,px,logx=bridges(cfg,n,seed=2001)
    loc_cfg=copy.deepcopy(cfg)
    loc_cfg['traffic']['external']=copy.deepcopy(cfg['traffic']['collocated'])
    y,py,logy=bridges(loc_cfg,n,seed=2002)
    P=np.kron(px,py)
    assert np.max(abs(PI@P-PI))<1e-14
    for row in logx:row['source']='external'
    for row in logy:row['source']='collocated'
    return x,y,P,logx+logy


class RadioFromArchive:
    """Exact reconstructed link powers, original data/ACK interpolators."""
    def __init__(self,cfg):
        rows=sorted([r for r in read_csv(INPUT/'20_channel_link.csv') if
                    r['scenario']=='combined' and r['activity_state']=='ext_off_local_off'],
                    key=lambda r:int(r['channel']))
        assert [int(r['channel']) for r in rows]==list(range(37))
        cols=['desired_data_dbm','desired_ack_dbm','noise_earbud_dbm','noise_phone_dbm',
              'external_earbud_on_dbm','external_phone_on_dbm','local_phone_on_dbm']
        self.Sd,self.Sa,self.Ne,self.Np,self.Je,self.Jp,self.Lp=[
            1e-3*10**(np.array([float(r[c]) for r in rows])/10) for c in cols]
        self.desense=cfg['traffic']['collocated']['full_busy_desensitization_phone_db']
        d=pd.read_csv(INPUT/'paper01_gfsk_per.csv',float_precision='round_trip')
        self.D=d[d.bit_block_length==560]
        self.A=pd.read_csv(INPUT/'paper01_gfsk_ack_per.csv')
        assert len(self.A)==len(self.D)==21
        self.ld=logit(np.clip(self.D.per_jeffreys.to_numpy(),1e-12,1-1e-12))
        self.la=logit(np.clip(self.A.per_jeffreys_monotone.to_numpy(),1e-12,1-1e-12))
        self.sd=self.D.sinr_db.to_numpy();self.sa=self.A.sinr_db.to_numpy()
    def eval(self,xd,xa,ya,local_scale_db=0.,desense_db=None):
        xd=np.atleast_1d(xd);xa=np.atleast_1d(xa);ya=np.atleast_1d(ya)
        if desense_db is None:desense_db=self.desense
        gain=(1-ya)+ya*10**(-desense_db/10)
        sd=10*np.log10(self.Sd[:,None]/(self.Ne[:,None]+self.Je[:,None]*xd))
        sa=10*np.log10(self.Sa[:,None]*gain/(self.Np[:,None]+self.Jp[:,None]*xa+
                            self.Lp[:,None]*10**(local_scale_db/10)*ya))
        return expit(np.interp(sd,self.sd,self.ld)),expit(np.interp(sa,self.sa,self.la))


def pair_per(radio,x,y,scenario):
    """Produce pathwise (d,a) arrays for all 16 joint endpoint pairs."""
    out={}
    for i,(sx,sy) in enumerate(STATES):
        for j,(tx,ty) in enumerate(STATES):
            bX=x[sx,tx];bY=y[sy,ty]
            xd,xa,ya=bX[:,0],bX[:,1],bY[:,1]
            if scenario=='external_only':ya=np.zeros_like(ya)
            stress=(scenario=='combined_local_stress')
            d,a=radio.eval(xd,xa,ya,local_scale_db=6. if stress else 0.,
                           desense_db=6. if stress else None)
            if scenario=='ideal_ACK':a=np.zeros_like(a)
            out[i,j]=(d,a)
    return out


def blocks(pairs,P,alpha,eta=0.):
    """Joint endpoint-weighted failure, delivery, ACK and R persistence blocks."""
    shape=(37,NZ,NZ)
    b={k:np.zeros(shape) for k in ('F','M','S','V','Z','W','M_eta','V_eta','qa')}
    response=np.zeros((37,NZ))
    for (i,j),(d,base_a) in pairs.items():
        a=base_a+eta*(1-base_a); da=1-base_a
        g=1-d+alpha*d
        weight=P[i,j]
        vals={
            'F':d, 'M':(1-d)*a, 'S':(1-d)*(1-a),
            'V':1-g*(1-a),'Z':g*(1-a),
            'W':d*(1-a), # -partial V / partial alpha
            'M_eta':(1-d)*da,'V_eta':g*da,
            'qa':a}
        for k,v in vals.items():b[k][:,i,j]=weight*v.mean(1)
        response[:,i]+=weight*g.mean(1)
    np.testing.assert_allclose(b['F']+b['M']+b['S'],np.broadcast_to(P,shape),atol=1e-13,rtol=0.)
    np.testing.assert_allclose(b['V']+b['Z'],np.broadcast_to(P,shape),atol=1e-13,rtol=0.)
    b['P']=P;b['response']=response
    return b


def vprod(v,M):
    return np.einsum('...i,...ij->...j',v,M)


def full_score(b,hops):
    """Independent 12-state flattened recursion, analogous to pinned Kernel.score."""
    A=np.zeros((37,NZ,3,NZ,3))
    A[:,:,0,:,0]=b['F'];A[:,:,0,:,1]=b['M'];A[:,:,0,:,2]=b['S']
    A[:,:,1,:,1]=b['V'];A[:,:,1,:,2]=b['Z'];A[:,:,2,:,2]=b['P']
    A=A.reshape(37,NZ*3,NZ*3)
    n=len(hops)
    state=np.zeros((n,NZ*3));state[:,::3]=PI
    tx=np.zeros(n);dup=np.zeros(n);resp=np.zeros(n)
    for k in hops.T:
        u=state[:,::3];r=state[:,1::3]
        tx+=(u+r).sum(1);dup+=r.sum(1)
        resp+=((u+r)*b['response'][k]).sum(1)
        state=vprod(state,A[k])
        np.testing.assert_allclose(state.sum(1),1,rtol=0,atol=1e-12)
    return np.stack((state[:,::3].sum(1),state[:,1::3].sum(1),state[:,2::3].sum(1),tx,dup,resp),axis=-1)


def reduced_score(b,hops):
    """8 transient-state masses, exact first-delivery/duplicate decomposition and sensitivities."""
    n,m=hops.shape
    u=np.broadcast_to(PI,(n,NZ)).copy();r=np.zeros_like(u)
    tx=np.zeros(n);dup=np.zeros(n);resp=np.zeros(n)
    # rc[:,j,:] is delivered but unconfirmed mass originating at opportunity j.
    rc=np.zeros((n,m,NZ))
    dup_parts=np.zeros((n,m));delivery=np.zeros((n,m));ack_miss=np.zeros((n,m));direct_confirm=np.zeros((n,m))
    before_u=np.zeros((n,m));before_r=np.zeros((n,m))
    tail=np.zeros((n,m-1))
    dr_alpha=np.zeros_like(u);dr_eta=np.zeros_like(u)
    ddup_alpha=np.zeros(n);ddup_eta=np.zeros(n)
    for i,k in enumerate(hops.T):
        before_u[:,i]=u.sum(1);before_r[:,i]=r.sum(1)
        tx+=(u+r).sum(1);dup+=r.sum(1)
        resp+=((u+r)*b['response'][k]).sum(1)
        dup_parts+=rc.sum(-1)
        # At opportunity i, origin j<i means duplicate number k=i-j.
        # The event "kth duplicate is attempted" occurs at exactly one i
        # for each possible origin j; sum their disjoint cohort masses.
        for j in range(i):
            tail[:,i-j-1]+=rc[:,j,:].sum(1)
        ddup_alpha+=dr_alpha.sum(1);ddup_eta+=dr_eta.sum(1)
        first_missed=vprod(u,b['M'][k])
        first_direct=vprod(u,b['S'][k])
        delivery[:,i]=(first_missed+first_direct).sum(1)
        ack_miss[:,i]=first_missed.sum(1);direct_confirm[:,i]=first_direct.sum(1)
        # Pathwise derivative of V in alpha is -W; M has no alpha derivative.
        dr_alpha=vprod(dr_alpha,b['V'][k])-vprod(r,b['W'][k])
        dr_eta=vprod(dr_eta,b['V'][k])+vprod(r,b['V_eta'][k])+vprod(u,b['M_eta'][k])
        # Previously created missed-first-ACK cohorts survive in R via V;
        # new R mass is first delivery followed by lost response.
        rc=np.einsum('...si,...ij->...sj',rc,b['V'][k])
        rc[:,i,:]=first_missed
        r=vprod(r,b['V'][k])+first_missed
        u=vprod(u,b['F'][k])
        np.testing.assert_allclose(rc.sum(1),r,rtol=0,atol=1e-12)
    U=u.sum(1);R=r.sum(1);C=1-U-R
    np.testing.assert_allclose(delivery.sum(1),1-U,rtol=0,atol=1e-12)
    np.testing.assert_allclose(delivery,ack_miss+direct_confirm,rtol=0,atol=1e-12)
    np.testing.assert_allclose(rc.sum((1,2)),R,rtol=0,atol=1e-12)
    np.testing.assert_allclose(dup_parts.sum(1),dup,rtol=0,atol=1e-12)
    np.testing.assert_allclose(tail.sum(1),dup,rtol=0,atol=1e-12)
    assert np.max(np.diff(tail,axis=1))<1e-12
    assert tail.min()>-1e-12 and tail.max()<1+1e-12
    assert dr_alpha.max()<1e-12 and ddup_alpha.max()<1e-12
    assert dr_eta.min()>-1e-12 and ddup_eta.min()>-1e-12
    return dict(out=np.stack((U,R,C,tx,dup,resp),axis=-1),
                first_delivery=delivery,first_ACK_miss=ack_miss,direct_confirm=direct_confirm,
                R_by_origin=rc.sum(-1),dup_by_origin=dup_parts,before_U=before_u,before_R=before_r,
                dR_dalpha=dr_alpha.sum(1),ddup_dalpha=ddup_alpha,
                dR_deta=dr_eta.sum(1),ddup_deta=ddup_eta,
                duplicate_tail=tail,duplicate_second_moment=tail@np.arange(1,2*m-2,2))


def duplicate_count_pmf(b,hops):
    """Separate count-augmented 12-state product check; R-entry increments count."""
    A=np.zeros((37,NZ,3,NZ,3))
    A[:,:,0,:,0]=b['F'];A[:,:,0,:,1]=b['M'];A[:,:,0,:,2]=b['S']
    A[:,:,1,:,1]=b['V'];A[:,:,1,:,2]=b['Z'];A[:,:,2,:,2]=b['P']
    A0=A.copy();A0[:,:,1,:,:]=0
    A1=A.copy();A1[:,:,0,:,:]=0;A1[:,:,2,:,:]=0
    A0=A0.reshape(37,NZ*3,NZ*3);A1=A1.reshape(37,NZ*3,NZ*3)
    n,m=hops.shape
    state=np.zeros((n,m,NZ*3));state[:,0,::3]=PI
    for k in hops.T:
        nxt=np.einsum('...ci,...ij->...cj',state,A0[k])
        nxt[:,1:,:]+=np.einsum('...ci,...ij->...cj',state[:,:-1,:],A1[k])
        state=nxt
    pmf=state.sum(-1)
    np.testing.assert_allclose(pmf.sum(-1),1,rtol=0,atol=1e-12)
    return pmf


def main():
    cfg=json.loads((INPUT/'pilot.json').read_text())
    x,y,P,logs=joint_paths(cfg)
    radio=RadioFromArchive(cfg)
    per={s:pair_per(radio,x,y,s) for s in
         ['ideal_ACK','external_only','combined_nominal','combined_local_stress']}
    # Actual pathwise monotonicity: DATA is invariant; ACK PER increases with
    # nominal local interference and with controlled +6dB leakage/6dB desense.
    for ij in per['combined_nominal']:
        ds=[per[s][ij][0] for s in per]; aa=[per[s][ij][1] for s in per]
        for d in ds[1:]:np.testing.assert_array_equal(ds[0],d)
        for a0,a1 in zip(aa[:-1],aa[1:]):assert np.min(a1-a0)>=-1e-13
    configs=[('ideal_ACK',.5,0.),('external_only',0.,0.),('external_only',.5,0.),('external_only',1.,0.),
             ('combined_nominal',0.,0.),('combined_nominal',.5,0.),('combined_nominal',1.,0.),
             ('combined_nominal',.5,.1),('combined_local_stress',.5,0.)]
    mrows=[];orows=[];erows=[];brows=[];lines=[];computed={}
    def report(s=''):
        print(s,flush=True);lines.append(s)
    report('Joint bridge-calibration ACK/decomposition investigation; exact sampled-kernel recursion.')
    report('Original 512 conditional paths/group, external seed2001, local seed2002; joint RF=[00,01,10,11], stationary.')
    report('Same external DATA potential path across every ACK/alpha scenario; stress local leakage +6dB, desense=6dB.')
    report('R_D and R_end are ppm; DUP and first-missed-ACK mass are per offered payload unless labeled ppm.')
    for scenario,alpha,eta in configs:
        b=blocks(per[scenario],P,alpha,eta)
        if alpha==.5 and eta==0. and scenario in ('external_only','combined_nominal'):
            archive_id='combined' if scenario=='combined_nominal' else scenario
            archived=sorted([r for r in read_csv(INPUT/'20_marginal.csv') if r['scenario']==archive_id],
                            key=lambda r:int(r['channel']))
            for arr,name in [(b['F'],'per_data'),(b['qa'],'per_ack')]:
                err=np.max(abs(PI@arr@np.ones(NZ)-[float(r[name]) for r in archived]))
                assert err<1e-12
                report(f'{scenario} archived {name} marginal max abs deviation {err:.4g}')
        for k in range(37):
            for i,j in product(range(NZ),repeat=2):
                brows.append(dict(scenario=scenario,alpha=alpha,eta=eta,channel=k,rf_start=i,rf_end=j,**{z:b[z][k,i,j] for z in ('F','M','S','V','Z','W','M_eta','V_eta')}))
        for start in STARTS:
            for mname,used in MAPS.items():
                h=horizon(used,start)
                out=reduced_score(b,h)
                full=full_score(b,h)
                err=np.max(abs(out['out']-full))
                assert err<1e-12
                U,R,C,Tx,Dup,Resp=out['out'].mean(0)
                pmf=duplicate_count_pmf(b,h)
                tails=np.flip(np.cumsum(np.flip(pmf[:,1:],axis=1),axis=1),axis=1)
                np.testing.assert_allclose(tails,out['duplicate_tail'],rtol=0,atol=1e-12)
                tail=out['duplicate_tail'].mean(0)
                second=out['duplicate_second_moment'].mean()
                np.testing.assert_allclose(second,pmf.mean(0)@(np.arange(h.shape[1])**2),rtol=0,atol=1e-12)
                mean_var=np.mean(out['duplicate_second_moment']-out['out'][:,4]**2)
                mixture_var=second-Dup**2
                fd=out['first_delivery'].mean(0);miss=out['first_ACK_miss'].mean(0);direct=out['direct_confirm'].mean(0)
                Rpart=out['R_by_origin'].mean(0);Dpart=out['dup_by_origin'].mean(0)
                row=dict(scenario=scenario,alpha=alpha,eta=eta,start=start,map=mname,channels=len(used),
                         delivery_miss_ppm=U*PPM,received_not_confirmed_ppm=R*PPM,unconfirmed_ppm=(U+R)*PPM,
                         confirmation_probability=C,expected_DATA_tx=Tx,expected_duplicate_tx=Dup,expected_response_tx=Resp,
                         P_Ndup_ge_1=tail[0],P_Ndup_ge_2=tail[1],P_Ndup_ge_3=tail[2],
                         P_Ndup_eq_0=pmf.mean(0)[0],P_Ndup_eq_1=pmf.mean(0)[1],
                         P_Ndup_eq_2=pmf.mean(0)[2],P_Ndup_eq_3=pmf.mean(0)[3],
                         duplicate_second_moment=second,duplicate_variance_horizon_mixture=mixture_var,
                         mean_event_conditional_duplicate_variance=mean_var,
                         first_delivery_mass=fd.sum(),first_delivery_missed_ACK_mass=miss.sum(),
                         conditional_missed_ACK_given_first_delivery=miss.sum()/fd.sum(),
                         direct_confirmation_mass=direct.sum(),later_confirmation_after_missed_first_ACK_mass=miss.sum()-R,
                         d_duplicate_d_alpha=out['ddup_dalpha'].mean(),d_terminal_R_ppm_d_alpha=PPM*out['dR_dalpha'].mean(),
                         d_duplicate_d_eta=out['ddup_deta'].mean(),d_terminal_R_ppm_d_eta=PPM*out['dR_deta'].mean(),
                         full_reduced_max_error=err)
                mrows.append(row);computed[scenario,alpha,eta,start,mname]=row
                if start==1000 and alpha==.5 and eta==0. and (scenario,mname) in ARCHIVE:
                    u0,d0=ARCHIVE[scenario,mname]
                    assert abs(U-u0)<1e-12 and abs(Dup-d0)<1e-12
                    report(f'archive parity {scenario}/{mname}: R_D diff={U-u0:.3g}, DUP diff={Dup-d0:.3g}')
                for i in range(h.shape[1]):
                    orows.append(dict(scenario=scenario,alpha=alpha,eta=eta,start=start,map=mname,first_delivery_opportunity=i+1,
                                      first_delivery_probability=fd[i],first_delivery_missed_ACK_probability=miss[i],
                                      direct_confirm_probability=direct[i],terminal_R_contribution_ppm=Rpart[i]*PPM,
                                      duplicate_attempt_contribution=Dpart[i],
                                      U_enter=out['before_U'][:,i].mean(),R_enter=out['before_R'][:,i].mean()))
                if start==57344 and mname in ('all37','K36_exclude1') and scenario=='combined_nominal' and alpha==.5 and eta==0.:
                    for j,seq in enumerate(h):
                        Er=out['out'][j]
                        erows.append(dict(start=start,map=mname,event_counter=start+j,hops=describe(seq),
                                          R_D_ppm=Er[0]*PPM,R_terminal_ppm=Er[1]*PPM,DUP=Er[4],
                                          first_delivery_missed_ACK_mass=out['first_ACK_miss'][j].sum()))
    # All DATA outcomes invariant for each fixed map and start; R/duplicates
    # ordered with alpha, local severity, and simulated extra ACK loss.
    for start,mname in product(STARTS,MAPS):
        get=lambda s,a=.5,e=0.:computed[s,a,e,start,mname]
        vals=[computed[s,a,e,start,mname]['delivery_miss_ppm'] for s,a,e in configs]
        assert max(vals)-min(vals)<1e-8
        for metric in ('expected_duplicate_tx','received_not_confirmed_ppm'):
            for s in ('external_only','combined_nominal'):
                seq=[get(s,a)[metric] for a in (0.,.5,1.)]
                assert seq[0]>=seq[1]-1e-12 and seq[1]>=seq[2]-1e-12
            seq=[get(s)[metric] for s in ('ideal_ACK','external_only','combined_nominal','combined_local_stress')]
            assert np.min(np.diff(seq))>=-1e-12
            assert get('combined_nominal',.5,.1)[metric]>=get('combined_nominal')[metric]-1e-12
        # Numerical derivative check around alpha=.5, eta=0.1 (avoid eta negative).
        h=horizon(MAPS[mname],start); eps=1e-5
        for which,center in [('alpha',.5),('eta',.1)]:
            def rr(t):
                a,e=(t,0.) if which=='alpha' else (.5,t)
                return reduced_score(blocks(per['combined_nominal'],P,a,e),h)['out'].mean(0)
            fd=(rr(center+eps)-rr(center-eps))/(2*eps)
            analytic=get('combined_nominal',.5,0. if which=='alpha' else .1)
            assert abs(fd[4]-analytic['d_duplicate_d_'+which])<1e-8
            assert abs(PPM*fd[1]-analytic['d_terminal_R_ppm_d_'+which])<1e-2
    report('\nRepresentative all37 and exclude1 results:')
    for start in STARTS:
        for mname in ('all37','K36_exclude1'):
            for label,a,e in configs:
                row=computed[label,a,e,start,mname]
                report(f'start{start} {mname} {label} alpha={a:g} eta={e:g}: '
                       f'R_D={row["delivery_miss_ppm"]:.8g} ppm, R_end={row["received_not_confirmed_ppm"]:.8g} ppm, '
                       f'DUP={row["expected_duplicate_tx"]:.8g}, first ACK miss={row["first_delivery_missed_ACK_mass"]:.8g}, '
                       f'dDUP/dalpha={row["d_duplicate_d_alpha"]:.8g}, dDUP/deta={row["d_duplicate_d_eta"]:.8g}')
    report('\nDuplicate-count tails and horizon-mixture variance, nominal all37 at start1000:')
    for label,a,e in configs:
        row=computed[label,a,e,1000,'all37']
        report(f'{label} alpha={a:g} eta={e:g} tails >=1,>=2,>=3: '
               f'{row["P_Ndup_ge_1"]:.9g}, {row["P_Ndup_ge_2"]:.9g}, {row["P_Ndup_ge_3"]:.9g}; '
               f'mean={row["expected_duplicate_tx"]:.9g}; variance={row["duplicate_variance_horizon_mixture"]:.9g}')
    report('\nArchived original nominal marginals and 8 fixed-map risk/duplicate pairs matched; reduced/full, cohort identities, duplicate PMF, monotonicities and derivative finite differences passed.')
    write_csv('joint_horizon_metrics.csv',mrows);write_csv('first_delivery_decomposition.csv',orows)
    write_csv('joint_blocks.csv',brows);write_csv('bridge_samples_logs.csv',logs);write_csv('selected_event_metrics.csv',erows)
    (HERE/'results.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
