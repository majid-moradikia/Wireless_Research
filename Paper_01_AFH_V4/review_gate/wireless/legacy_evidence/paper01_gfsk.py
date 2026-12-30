"""Paper 01: LE 1M nominal GFSK waveform-level PER experiment.

Ideal synchronization, uncoded random bit blocks (not complete LL packets),
flat desired channel, band-limited Gaussian equivalent noise/interference,
nominal h=BT=0.5. No real Wi-Fi OFDM waveform or device calibration.
SINR = unit desired TX waveform power / equivalent disturbance power
integrated through the unit-DC-gain receiver filter (1 MHz ENBW).
"""
from pathlib import Path
import csv
import numpy as np
from scipy.signal import firwin, fftconvolve
from scipy.optimize import brentq
from scipy.stats import beta

RS = 1e6
SPS = 8
FS = RS*SPS
BT = .5
H = .5
GUARD = 16
BANDWIDTH = 1e6
LENGTHS = (160, 560)
SNR_DB = np.arange(-8, 33, 2, dtype=float)
N_PACKETS = 8000
BATCH = 128
SEED = 12841

def gaussian_pulse(bt=BT, sps=SPS):
    # Frequency response amplitude 1/sqrt(2) at f=B=BT/T.
    # Time standard deviation in symbol units sqrt(ln2)/(2*pi*BT).
    t=np.arange(-4*sps,4*sps+1)/sps
    sigma=np.sqrt(np.log(2))/(2*np.pi*bt)
    g=np.exp(-.5*(t/sigma)**2)
    return g/g.sum()

def receive_filter():
    # Linear-phase baseband FIR with equivalent noise bandwidth 1 MHz
    # (two-sided complex baseband), i.e. integral |H(f)|^2 df.
    def taps(cutoff):
        return firwin(81,cutoff,fs=FS,window=("kaiser",7.0))
    cutoff=brentq(lambda c: FS*np.sum(taps(c)**2)-BANDWIDTH,
                  .35e6,.75e6)
    return taps(cutoff)

def transmit(bits):
    # bits: (packets, symbols), with guard symbols on each end.
    symbols=2*bits.astype(float)-1
    nrz=np.repeat(symbols,SPS,axis=1)
    shaped=fftconvolve(nrz,gaussian_pulse()[None,:],mode="same",axes=1)
    # Normalized instantaneous frequency deviation +/- h*Rs/2.
    f=H*RS/2*shaped
    phase=np.concatenate([np.zeros((len(bits),1)),
                         np.cumsum(2*np.pi*f/FS,axis=1)],axis=1)
    return np.exp(1j*phase), f

def filt(x,h):
    return fftconvolve(x,h[None,:],mode="same",axes=1)

def boundary_samples(x,length=max(LENGTHS)):
    idx=(GUARD+np.arange(length+1))*SPS
    return x[:,idx]

def detect(boundaries):
    # Differential phase over a symbol; decision sign.
    # Perfect symbol timing and CFO assumed; no packet acquisition.
    phase=np.angle(boundaries[:,1:]*np.conj(boundaries[:,:-1]))
    return (phase>0).astype(np.uint8)

def exact_interval(errors,N,alpha=.05):
    # Clopper-Pearson two-sided interval for independent packet trials.
    lo=0. if errors==0 else float(beta.ppf(alpha/2,errors,N-errors+1))
    hi=1. if errors==N else float(beta.ppf(1-alpha/2,errors+1,N-errors))
    return lo,hi

def verify(h):
    assert np.isclose(h.sum(),1)
    np.testing.assert_allclose(FS*np.sum(h*h),BANDWIDTH,rtol=1e-10)
    # Long runs: exact nominal frequency deviation at settled samples.
    bits=np.vstack([np.zeros(2*GUARD+max(LENGTHS),np.uint8),
                    np.ones(2*GUARD+max(LENGTHS),np.uint8),
                    np.tile([0,1],(2*GUARD+max(LENGTHS))//2)]).astype(np.uint8)
    x,f=transmit(bits)
    np.testing.assert_allclose(np.abs(x),1,atol=1e-14)
    np.testing.assert_allclose(f[:2,GUARD*SPS:-(GUARD*SPS)],
                              np.broadcast_to(np.array([-250000.,250000.])[:,None],
                                              (2,max(LENGTHS)*SPS)),atol=1e-7)
    alt=np.max(np.abs(f[2,GUARD*SPS:-(GUARD*SPS)]))
    print("Alternating-sequence maximum nominal deviation (Hz)",alt,flush=True)
    assert 185000<=alt<=250000
    rng=np.random.default_rng(67)
    bits=rng.integers(0,2,(256,2*GUARD+max(LENGTHS)),dtype=np.uint8)
    x,_=transmit(bits)
    np.testing.assert_array_equal(detect(boundary_samples(filt(x,h))),
                                  bits[:,GUARD:GUARD+max(LENGTHS)])
    # Check the chosen complex noise normalization quantitatively.
    z=(rng.normal(size=(256,4097))+1j*rng.normal(size=(256,4097)))/np.sqrt(2)
    n=filt(z*np.sqrt(FS/BANDWIDTH),h)
    v=np.mean(abs(n[:,100:-100])**2)
    assert .95<=v<=1.05
    print("Constant envelope, nominal deviation, noiseless packet decoding, "
          "filter ENBW and noise power tests: PASS; noise power",v,flush=True)

def run(directory):
    directory=Path(directory)
    h=receive_filter()
    verify(h)
    rng=np.random.default_rng(SEED)
    maxlen=max(LENGTHS)
    lengths=np.array(LENGTHS)
    errors=np.zeros((len(SNR_DB),len(lengths)),dtype=np.int64)
    biterrors=np.zeros_like(errors)
    for start in range(0,N_PACKETS,BATCH):
        count=min(BATCH,N_PACKETS-start)
        bits=rng.integers(0,2,(count,2*GUARD+maxlen),dtype=np.uint8)
        truth=bits[:,GUARD:GUARD+maxlen]
        x,_=transmit(bits)
        sig=boundary_samples(filt(x,h))
        z=(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))/np.sqrt(2)
        # Disturbance is iid complex white before filtering; normalized
        # filtered variance = 1 for nominal 0 dB reference SINR.
        n=boundary_samples(filt(z*np.sqrt(FS/BANDWIDTH),h))
        for i,snr in enumerate(SNR_DB):
            bad=detect(sig+n*10**(-snr/20))!=truth
            for j,L in enumerate(lengths):
                b=bad[:,:L]
                errors[i,j]+=b.any(axis=1).sum()
                biterrors[i,j]+=b.sum()
    rows=[]
    for i,snr in enumerate(SNR_DB):
        for j,L in enumerate(lengths):
            e=int(errors[i,j])
            b=int(biterrors[i,j])
            lo,hi=exact_interval(e,N_PACKETS)
            ber=b/(N_PACKETS*int(L))
            # IID bit-error approximation is diagnostic only. Direct packet
            # failure count retains within-packet dependence of receiver errors.
            iid=-np.expm1(L*np.log1p(-ber))
            rows.append(dict(sinr_db=snr,bit_block_length=int(L),n_packets=N_PACKETS,
                             packet_errors=e,bit_errors=b,ber=ber,per=e/N_PACKETS,
                             per_ci95_low=lo,per_ci95_high=hi,
                             per_iid_bit_approx=float(iid),
                             per_jeffreys=(e+.5)/(N_PACKETS+1)))
        print(f"SINR {snr:5.1f} dB: PER 160 / 560 {errors[i,0]/N_PACKETS:.7g} / {errors[i,1]/N_PACKETS:.7g}; "
              f"errors {errors[i,0]} / {errors[i,1]}",flush=True)
    assert np.all(errors[:,0]<=errors[:,1])
    assert np.all((errors>=0)&(errors<=N_PACKETS))
    assert errors[0].min() > .95*N_PACKETS and errors[-1].max()<.01*N_PACKETS
    path=directory/"paper01_gfsk_per.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print("Wrote",path,flush=True)

if __name__=="__main__":
    run(Path(__file__).resolve().parent)
