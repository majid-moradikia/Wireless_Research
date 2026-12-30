"""80-bit random-block LE-1M GFSK surrogate for a minimum-length CIS Null PDU.

Same simulated receiver and Gaussian-equivalent noise as Stage 9.
Ideal synchronization, random 80 bits, not a real encoded CIS packet.
Independent seed; individual Clopper-Pearson endpoints, not simultaneous bounds.
"""
import csv
from pathlib import Path
import numpy as np
from paper01_gfsk import (SPS,FS,BANDWIDTH,GUARD,SNR_DB,receive_filter,
                           transmit,filt,boundary_samples,detect,exact_interval)

L=80
N=8000
B=128
SEED=12842

def run():
    h=receive_filter()
    rng=np.random.default_rng(SEED)
    E=np.zeros(len(SNR_DB),int)
    BE=np.zeros_like(E)
    for st in range(0,N,B):
        n=min(B,N-st)
        b=rng.integers(0,2,(n,2*GUARD+L),dtype=np.uint8)
        truth=b[:,GUARD:GUARD+L]
        s,_=transmit(b)
        sig=boundary_samples(filt(s,h),L)
        z=(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))/np.sqrt(2)
        noise=boundary_samples(filt(z*np.sqrt(FS/BANDWIDTH),h),L)
        if st==0:np.testing.assert_array_equal(detect(sig),truth)
        for i,db in enumerate(SNR_DB):
            err=detect(sig+noise*10**(-db/20))!=truth
            E[i]+=err.any(axis=1).sum()
            BE[i]+=err.sum()
    assert E[0]>.95*N and E[-1]<.01*N
    rows=[]
    for i,db in enumerate(SNR_DB):
        lo,hi=exact_interval(int(E[i]),N)
        rows.append(dict(sinr_db=db,bit_block_length=L,n_packets=N,
                         packet_errors=E[i],bit_errors=BE[i],per=E[i]/N,
                         per_jeffreys=(E[i]+.5)/(N+1),per_ci95_low=lo,per_ci95_high=hi))
    # Monotone upper envelope from each actual SINR point to higher-SINR
    # points; avoids tiny upward fluctuations in use of the curve.
    for key in ["per_jeffreys","per_ci95_high"]:
        raw=np.array([r[key] for r in rows])
        v=np.maximum.accumulate(raw[::-1])[::-1]
        for r,x in zip(rows,v):r[key+"_monotone"]=x
    out=Path(__file__).resolve().parent/"paper01_gfsk_ack_per.csv"
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("80 bit random-block PER simulation:",N,"per SINR; errors",E.tolist(),flush=True)

if __name__=="__main__":run()
