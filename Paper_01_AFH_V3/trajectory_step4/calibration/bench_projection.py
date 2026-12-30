"""Diagnostic only: compare frozen raw C projection and equivalent FFT."""
import time,numpy as np
from scipy.signal import fftconvolve
from calibrate_step4 import (TrajectoryPHY,project,conditional_paths,_white,MASK_SAMPLES,L,P,TAU)
from trajectory_phy import FS,B,SPS,HALF
rx=TrajectoryPHY();rng=np.random.default_rng(7201679);mask=conditional_paths(64,0,0,P,TAU,rng).states()
zt=_white(rng,mask.shape);ze=_white(rng,mask.shape);ix=HALF+np.arange(L+1)*SPS
f=lambda: tuple(np.ascontiguousarray(fftconvolve(z0,rx.h[None,:],mode='same',axes=1)[:,ix]*np.sqrt(FS/B)) for z0 in (zt,ze*mask))
c=lambda:project(zt,ze,mask,rx.h)
a,b=f();u,v=c();np.testing.assert_allclose(a,u,rtol=2e-14,atol=2e-14);np.testing.assert_allclose(b,v,rtol=2e-14,atol=2e-14)
for j in range(3):
 for name,fun in (('fft',f),('C',c)):
  t=time.monotonic();fun();print(name,time.monotonic()-t,flush=True)
