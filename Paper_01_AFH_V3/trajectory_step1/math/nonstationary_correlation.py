#!/usr/bin/env python3
"""Independent 81-tap overlap sum to quantify boundary correlations near activity jumps."""
import numpy as np
from scipy.signal import firwin
from scipy.optimize import brentq
fs=8e6;B=1e6
taps=lambda f:firwin(81,f,fs=fs,window=("kaiser",7.0))
h=taps(brentq(lambda f: fs*np.sum(taps(f)**2)-B,.35e6,.75e6))
L=560;M=40;sps=8
n=L*sps+81; k=np.arange(n)-M
for name,x in [("OFF",np.zeros(n)),("ON",np.ones(n)),("front_half",(k<L*sps/2).astype(float)),("middle",( (k>=.2*L*sps)&(k<.4*L*sps)).astype(float))]:
    v=.01+.06*x; win=np.lib.stride_tricks.sliding_window_view(v,81)[::8]
    diag=(fs/B)*(win@(h*h)); corr=[]
    for lag in range(1,11):
        d=lag*8
        c=(fs/B)*win[lag:,:81-d]@(h[:81-d]*h[d:])
        cc=c/np.sqrt(diag[:-lag]*diag[lag:]);ix=np.argmax(abs(cc))
        corr.append((abs(cc[ix]),lag,ix,float(cc[ix])))
    print(name,"max |symbol-boundary correlation|, lag, start index, signed:",max(corr))
