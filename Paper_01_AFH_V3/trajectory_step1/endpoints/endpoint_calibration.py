"""Independent endpoint experiment: two-path GFSK, actual whole guarded path OFF/ON.

Fresh random bits/guards and independent complex thermal and external fields.
Common bits/noise across channels and off/on (paired); iid across packets.
No importance sampling or zero-count smoothing. All 37 physical BLE channels.
"""
from pathlib import Path
import argparse,csv,json,sys,time,hashlib
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import beta
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phy_investigation/waveform'))
import run_waveform as w
modem=w.modem
phy=w.phy

def cp(e,n,a):
    return (0. if e==0 else float(beta.ppf(a/2,e,n-e+1)),
            1. if e==n else float(beta.ppf(1-a/2,e+1,n-e)))

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--packets',type=int,default=32768)
    arg.add_argument('--batch',type=int,default=128)
    args=arg.parse_args()
    seed=886539
    rng=np.random.default_rng(seed)
    cfg=json.loads((w.OLD/'pinned/pilot.json').read_text())
    radio=phy.Radio(cfg,w.OLD/'pinned')
    l=cfg['link']; rho=l['second_path_relative_amplitude']; td=l['second_path_delay_ns']*1e-9
    P=phy.dbm_to_w(l['desired_data_ref_dbm'])
    a=1/np.sqrt(1+rho*rho)
    b=rho*a*np.exp(1j*(l['second_path_phase_rad']-2*np.pi*(radio.freq-l['reference_frequency_mhz'])*1e6*td))
    h=modem.receive_filter(); dt=w.fracdelay_taps(td*modem.FS)
    B=modem.BANDWIDTH; scale=np.sqrt(modem.FS/B)
    thermal_std=np.sqrt(radio.ne/P); ext_std=np.sqrt(radio.ext_e/P)
    L=cfg['ble']['data_bits']; guard=modem.GUARD
    counts=np.zeros((37,2),dtype=np.int64)
    ns=0; t0=time.monotonic(); err=0.
    for start in range(0,args.packets,args.batch):
        n=min(args.batch,args.packets-start)
        bits=rng.integers(0,2,(n,L+2*guard),dtype=np.uint8)
        truth=np.ascontiguousarray(bits[:,guard:guard+L])
        x,_=modem.transmit(bits)
        rx=modem.filt(x,h); d=fftconvolve(rx,dt[None,:],mode='same',axes=1)
        s0=modem.boundary_samples(rx,L); sd=modem.boundary_samples(d,L)
        def draw():
            return (rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))/np.sqrt(2)
        thermal=np.ascontiguousarray(modem.boundary_samples(modem.filt(draw()*scale,h),L)*thermal_std)
        ext=np.ascontiguousarray(modem.boundary_samples(modem.filt(draw()*scale,h),L))
        for k in range(37):
            signal=np.ascontiguousarray(a*s0+b[k]*sd)
            off=w.detect_sum(signal,thermal,ext,0.,truth)
            on=w.detect_sum(signal,thermal,ext,ext_std[k],truth) if ext_std[k]>0 else off
            if start==0:
                np.testing.assert_array_equal(off,(modem.detect(signal+thermal)!=truth).any(axis=1))
                np.testing.assert_array_equal(on,(modem.detect(signal+thermal+ext_std[k]*ext)!=truth).any(axis=1))
            counts[k,0]+=off.sum()
            counts[k,1]+=on.sum()
        ns+=n
        if ns%8192==0 or ns==args.packets:
            print(f'{ns}/{args.packets} packets, {time.monotonic()-t0:.1f}s',flush=True)
            np.save(HERE/'endpoint_counts_checkpoint.npy',counts)
    finalize(counts,ns,seed,args.batch,time.monotonic()-t0,radio,ext_std,h)

def finalize(counts,ns,seed,batch,elapsed_s,radio,ext_std,h):
    n=ns
    # 37 OFF cells and 11 distinct ON cells (others exactly equal by construction).
    m=37+np.count_nonzero(ext_std)
    rows=[]
    for k in range(37):
        for x in (0,1):
            e=int(counts[k,x])
            lo,hi=cp(e,n,.05); slo,shi=cp(e,n,.05/m)
            rows.append(dict(channel=k,frequency_mhz=float(radio.freq[k]),state=x,
                external_coupled=bool(ext_std[k]>0),center_sinr_db=float(10*np.log10(radio.data[k]/(radio.ne+x*radio.ext_e[k]))),
                trials=n,packet_errors=e,per=e/n,cp95_low=lo,cp95_high=hi,
                simultaneous_cp95_low=slo,simultaneous_cp95_high=shi))
    with open(HERE/'endpoint_calibration.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    meta=dict(seed=seed,packets=n,batch=batch,distinct_cells=int(m),elapsed_s=elapsed_s,
              sources=w.src_manifest(),zero_count_upper_pointwise=cp(0,n,.05)[1],
              zero_count_upper_simultaneous=cp(0,n,.05/m)[1],
              filter_enbw_hz=float(modem.FS*(h*h).sum()),
              planned_initial_packets=131072,analysis_packets=ns,
              scope='Exactly constant OFF/ON over guarded path. Synthetic nominal link; independent fresh packet trials. Marginal intervals; Bonferroni over distinct endpoints does not require cross-cell independence. No smoothed floor.',
              python=sys.version,numpy=np.__version__)
    (HERE/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':
    main()
