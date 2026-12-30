"""Independent FFT waveform and covariance validation for reverse receiver."""
from receiver import *
from receiver import _white
import json
def main():
  r=ReversePHY(); rng=np.random.default_rng(22915473);n=96; m=len(RESPONSE_TIMES)
  xx=sampled_full_masks(n,P,TAUX,rng,RESPONSE_TIMES); yy=sampled_full_masks(n,P,TAUY,rng,RESPONSE_TIMES)
  # Deliberately force mixed and constant gates to challenge receiver projection.
  xx[0:24]=rng.integers(0,2,(24,m),dtype=np.uint8); yy[0:24]=rng.integers(0,2,(24,m),dtype=np.uint8)
  yy[24:48]=1;yy[48:]=0
  bits=rng.integers(0,2,(n,RESPONSE_BITS+2*modem.GUARD),dtype=np.uint8)
  nt,ne,nl=(_white(rng,(n,m)) for _ in range(3))
  got=r.evaluate(bits,xx,yy,nt,ne,nl,[0,2],[3,20,36])
  tx,_=modem.transmit(bits);sd=fftconvolve(tx,r.forward.delay_taps[None,:],mode='same',axes=1)
  st=modem.GUARD*SPS-HALF;idx=HALF+np.arange(RESPONSE_BITS+1)*SPS
  truth=bits[:,modem.GUARD:modem.GUARD+RESPONSE_BITS]
  check=np.zeros_like(got); err=0.
  for sc in range(4):
    x=xx if sc in (1,3) else np.zeros_like(xx);y=yy if sc in (2,3) else np.zeros_like(yy)
    gain=np.where(y,r.gY,1.)
    for i,phase in enumerate([0,2]):
      for j,k in enumerate([3,20,36]):
        raw=(r.a*tx[:,st:st+m]+r.b[phase,k]*sd[:,st:st+m])*gain + np.sqrt(FS/B)*(r.ampN*nt+r.ampX[k]*ne*x+r.ampY[k]*nl*y)
        bb=fftconvolve(raw,r.h[None,:],mode='same',axes=1)[:,idx]
        # Exact differential sign check and direct FFT reference to Polyphase.
        check[sc,i,j]=(modem.detect(bb)!=truth).any(1)
        err=max(err,float(np.max(abs(bb-r.project(raw)))))
  np.testing.assert_array_equal(check,got)
  assert err<2e-14
  # Explicit covariance for a predetermined mixed sample mask pair, independently
  # validate three projected proper white fields and normalization by sample means.
  x=xx[0];y=yy[1];N=4000;k=6
  a=FS/B*(r.ampN**2+r.ampX[k]**2*x+r.ampY[k]**2*y)
  h=r.h;phi=np.zeros((RESPONSE_BITS+1,m))
  for i in range(RESPONSE_BITS+1):phi[i,i*SPS:i*SPS+FIR_LENGTH]=h[::-1]
  cov=(phi*a)@phi.T
  zz=[]
  for j in range(0,N,128):
    n1=min(128,N-j);raw=np.sqrt(a)*_white(rng,(n1,m))
    # Compare via independent FFT reference; only selected projection columns.
    z=fftconvolve(raw,h[None,:],mode='same',axes=1)[:,idx]
    zz.append(z)
  z=np.concatenate(zz)
  select=np.array([0,1,4,20,44,51,79,80]);sub=z[:,select];c=sub.T@sub.conj()/N;t=cov[np.ix_(select,select)]
  # Dimensionless normalized error vs standard errors for complex covariance.
  diag=np.diag(t).real;se=np.sqrt(diag[:,None]*diag[None,:]/N)
  discrepancy=np.max(np.abs(c-t)/se)
  assert discrepancy<5.
  # Gain normalization & disabled-source structural consistency.
  np.testing.assert_array_equal(r.evaluate(bits,np.zeros_like(xx),np.zeros_like(yy),nt,ne,nl,[0],[6])[0],
      r.evaluate(bits,np.zeros_like(xx),np.zeros_like(yy),nt,ne,nl,[0],[6])[3])
  print('PASS paired FFT/explicit projection decisions, states',got.size,'max projection abs',err,
      'covariance max standardized complex discrepancy',discrepancy)
  (HERE/'reverse_validation.json').write_text(json.dumps(dict(decision_fixtures=int(got.size),max_projection_abs_error=err,covariance_trials=N,
       max_standardized_complex_covariance_discrepancy=float(discrepancy)),indent=2)+'\n')
if __name__=='__main__':main()
