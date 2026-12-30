#!/usr/bin/env python3
"""Compare independently simulated full DATA events to calibrated shifted kernels.

Do not pool pairwise dependent laws/channels/endpoints. Direct 95% CP is per
event outcome. Matrix intervals propagate the kernel calibration's explicitly
simultaneous component family (788 conservative count) through nonnegative
products; each direct interval remains marginal.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent
PI=np.array([.9,.1]); M=4
LABELS=('zero_run','alternating','seeded_random')
KEYS=('F','F_lo','F_hi','F_sim_lo','F_sim_hi')
def tr(tau,t=1000.):
    a=np.exp(-t/tau)
    return np.array([[.9+.1*a,.1*(1-a)],[.9*(1-a),.1+.9*a]])
def row(seq,law,bank,Z):
    # Z is dict of tensors for a single tau, shape (B,37 or 9,2,2).
    ix={int(k):i for i,k in enumerate(Z['channels'])}
    def product(matrices):
        v=PI.copy()
        for k in seq:v=v @ matrices[ix[k]]
        return v
    out=[]
    for key in KEYS:
        a=Z[key]
        if law=='shared':
            assert a.shape[0]==len(bank)
            v=sum(product(a[b]) for b in range(len(bank)))/len(bank)
        elif law=='iid_bank':
            assert a.shape[0]==len(bank)
            v=product(a.mean(axis=0))
        elif law=='iid_random_bits':
            assert a.shape[0]==1
            v=product(a[0])
        else:
            assert law.startswith('fixed')
            v=product(a[int(law[5:])])
        out.append(v)
    return np.array(out)
def load_checkpoint(tau,mode,bank,kdir):
    fname=kdir/f'{mode}_tau{int(tau)}.npz'
    if not fname.exists():return None
    with np.load(fname,allow_pickle=False) as f:
        Z={k:f[k] for k in f.files}
    assert np.isclose(Z['tau_us'],tau)
    assert int(Z['components'])==788
    assert Z['role'].item()==mode
    if mode=='fixed':
        np.testing.assert_array_equal(Z['block_bank'],bank)
        np.testing.assert_array_equal(Z['block_labels'],LABELS)
    else: assert Z['block_bank'].shape==(0,bank.shape[1])
    F,lo,hi,sl,su=map(Z.__getitem__,KEYS)
    np.testing.assert_allclose(Z['P'],tr(tau),atol=2e-15,rtol=2e-15)
    for s in (F,lo,hi,sl,su):assert np.isfinite(s).all()
    for left,right in ((np.zeros_like(sl),sl),(sl,lo),(lo,F),(F,hi),(hi,su),(su,tr(tau))):
        assert np.max(left-right)<=3e-15
    Z['sha256']=hashlib.sha256(fname.read_bytes()).hexdigest()
    return Z
def descriptors(v):
    return dict(matrix_risk=v[0],matrix_propagated_local_row_lo=v[1],matrix_propagated_local_row_hi=v[2],
                matrix_simultaneous95_lo=v[3],matrix_simultaneous95_hi=v[4])
def compare_interval(v,dlo,dhi):
    return dict(matrix_point_inside_direct_ci95=bool(dlo<=v[0]<=dhi),
                matrix_simultaneous95_overlaps_direct_ci95=bool(v[3]<=dhi and dlo<=v[4]))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kdir',type=Path,default=HERE.parent/'kernel')
    ap.add_argument('--complete',action='store_true',help='require both tau × both modes')
    args=ap.parse_args()
    d=pd.read_csv(HERE/'direct_waveform_events.csv')
    ep=pd.read_csv(HERE/'direct_waveform_endpoints.csv')
    sh=pd.read_csv(HERE/'direct_waveform_shared_vs_iid.csv')
    bank=np.load(HERE/'direct_block_bank.npy',allow_pickle=False)
    rr=[];ee=[];ss=[];missing=[];hashes={}
    for tau in sorted(d.tau_us.unique()):
        modes={}
        for mo in ('fixed','iid'):
            Z=load_checkpoint(tau,mo,bank,args.kdir)
            if Z is not None:
                modes[mo]=Z
                hashes[f'{mo}_tau{int(tau)}.npz']=Z['sha256']
            else: missing.append(f'{mo}_tau{int(tau)}.npz')
        if not modes:continue
        raw=np.load(HERE/f'direct_tau{int(tau)}.npz',allow_pickle=False)
        np.testing.assert_array_equal(raw['bank'],bank)
        ch={int(c):i for i,c in enumerate(raw['channels'])}
        n=len(raw['prior'])
        for r in d[d.tau_us==tau].itertuples(index=False):
            mode='iid' if r.law=='iid_random_bits' else 'fixed'
            if mode not in modes:continue
            seq=tuple(map(int,r.sequence.split('-')))
            v=row(seq,r.law,bank,modes[mode])
            want=r.misses
            # Independently verify direct CSV count by recomputing raw outcomes.
            if r.law=='iid_random_bits':
                failed=np.stack([raw['iid_random_errors'][:,i,ch[k]] for i,k in enumerate(seq)],axis=1).all(1)
            else:
                s=np.stack([raw['fixed_errors'][:,i,:,ch[k]] for i,k in enumerate(seq)],axis=1)
                if r.law=='shared':labels=np.broadcast_to(raw['shared_b'][:,None],(n,M))
                elif r.law=='iid_bank':labels=raw['iid_b']
                else:labels=np.full((n,M),int(r.law[5:]))
                failed=np.take_along_axis(s,labels[:,:,None],axis=2)[:,:,0].all(1)
            assert int(failed.sum())==want and n==r.n_events
            vs=v.sum(1)
            rec=dict(**r._asdict(),**descriptors(vs),**compare_interval(vs,r.direct_ci95_lo,r.direct_ci95_hi),
                     direct_minus_matrix=r.direct_risk-vs[0],kernel_mode=mode)
            rr.append(rec)
            ej=ep[(ep.tau_us==tau)&(ep.sequence==r.sequence)&(ep.law==r.law)]
            assert len(ej)==2
            for j in ej.itertuples(index=False):
                assert (failed&(raw['end']==j.end)).sum()==j.joint_miss_count
                vv=v[:,int(j.end)]
                ee.append(dict(**j._asdict(),**descriptors(vv),
                               **compare_interval(vv,j.direct_ci95_lo,j.direct_ci95_hi),
                               direct_minus_matrix=j.direct_joint_risk-vv[0],kernel_mode=mode))
        if 'fixed' in modes:
            for q in sh[sh.tau_us==tau].itertuples(index=False):
                seq=tuple(map(int,q.sequence.split('-')))
                a=row(seq,'shared',bank,modes['fixed']).sum(1)
                b=row(seq,'iid_bank',bank,modes['fixed']).sum(1)
                lo=a[3]-b[4];hi=a[4]-b[3]
                ss.append(dict(**q._asdict(),matrix_shared=a[0],matrix_iid_bank=b[0],
                               matrix_shared_minus_iid=a[0]-b[0],matrix_gap_sim95_lo=lo,matrix_gap_sim95_hi=hi,
                               incorrect_shared_average_before_product=b[0],
                               predicted_gap_inside_paired_ci95=bool(q.paired_ci95_lo<=a[0]-b[0]<=q.paired_ci95_hi),
                               matrix_gap_sim95_overlaps_paired_ci95=bool(lo<=q.paired_ci95_hi and q.paired_ci95_lo<=hi)))
        raw.close()
    assert rr, 'No matching direct waveform and kernel outputs yet'
    if args.complete:
        assert len(d.tau_us.unique())==2 and not missing and len(rr)==len(d) and len(ee)==len(ep)
    r=pd.DataFrame(rr); e=pd.DataFrame(ee); s=pd.DataFrame(ss)
    r.to_csv(HERE/'waveform_direct_vs_matrix.csv',index=False,float_format='%.17g')
    e.to_csv(HERE/'waveform_joint_endpoints_vs_matrix.csv',index=False,float_format='%.17g')
    s.to_csv(HERE/'waveform_shared_vs_iid_matrix.csv',index=False,float_format='%.17g')
    status=dict(complete=(len(d.tau_us.unique())==2 and not missing and len(rr)==len(d)),missing_checkpoints=missing,
                waveform_risk_rows=len(r),joint_endpoint_rows=len(e),gap_rows=len(s),source_checkpoint_sha256=hashes,
                risk_matrix_point_inside_direct_ci95=int(r.matrix_point_inside_direct_ci95.sum()),
                risk_simultaneous_matrix_band_overlaps_marginal_direct_ci95=int(r.matrix_simultaneous95_overlaps_direct_ci95.sum()),
                endpoint_matrix_point_inside_direct_ci95=int(e.matrix_point_inside_direct_ci95.sum()),
                endpoint_simultaneous_matrix_band_overlaps_marginal_direct_ci95=int(e.matrix_simultaneous95_overlaps_direct_ci95.sum()),
                confidence='Matrix calibration CP family simultaneous 95% for component errors per predeclared 788 bound, propagated entrywise by monotonic products. Direct event CI marginal binomial CP95, paired-gap marginal 95%. Overlap is descriptive, not a null test or blanket simultaneous confidence statement.')
    (HERE/'comparison_metadata.json').write_text(json.dumps(status,indent=2)+'\n')
    print(r[['tau_us','sequence','law','misses','n_events','direct_risk','direct_ci95_lo','direct_ci95_hi','matrix_risk','matrix_simultaneous95_lo','matrix_simultaneous95_hi','matrix_simultaneous95_overlaps_direct_ci95']].to_string(index=False,float_format=lambda v:f'{v:.7g}'))
    print(s.to_string(index=False,float_format=lambda v:f'{v:.7g}'))
    print(json.dumps(status,indent=2))
if __name__=='__main__':main()
