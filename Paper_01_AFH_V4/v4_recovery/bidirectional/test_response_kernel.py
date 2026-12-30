"""Independent contraction check and CTMC limiting behavior; no calibration rerun."""
from receiver import *
import json
def main():
    f=np.load(HERE/'response_calibration.npz')
    q=f['q'];cnt=f['counts']; n=f['n'];G=f['G']
    assert int(n.sum())==24576 and (cnt>=0).all() and (cnt<=n).all()
    # Independently reconstruct exact joint stratum weights from explicit
    # scalar analytic transition rather than shared components/Pz.
    def manual(p,tau,W):
        out=np.zeros((2,6,2))
        for initial in (0,1):
            atom=np.exp(-W*((1-p) if initial else p)/tau)
            out[initial,initial,initial]=atom
            for end in (0,1):
                sta=p if end else 1-p
                v=sta+np.exp(-W/tau)*(float(initial==end)-sta)
                out[initial,2+2*initial+end,end]=max(0.,v-(atom if initial==end else 0.))
        return out
    cx=manual(P,TAUX,RESPONSE_SUPPORT);cy=manual(P,TAUY,RESPONSE_SUPPORT)
    independent=np.zeros_like(G)
    for x in range(2):
      for y in range(2):
        for xp in range(2):
          for yp in range(2):
            for i in range(6):
              for j in range(6):
                independent[...,2*x+y,2*xp+yp]+=q[...,i,j]*cx[x,i,xp]*cy[y,j,yp]
    err=float(abs(independent-G).max());np.testing.assert_allclose(independent,G,atol=4e-15,rtol=1e-11)
    for case in (0,1,2):
        M=G[case].reshape(3,37,2,2,2,2)
        # Explicit irrelevant-state product check against its unobserved
        # stochastic transition; disabled source latent activity retained.
        if case in (0,1):
            xmat=M[:,:, :,0,:,:].sum(-1)
            pred=np.einsum('...ij,kl->...ikjl',xmat,transition(RESPONSE_SUPPORT,P,TAUY)).reshape(3,37,4,4)
            np.testing.assert_allclose(G[case],pred,atol=4e-15)
        if case in (0,2):
            ymat=M[:,:,0,:,:, :].sum(-2)
            pred=np.einsum('ij,...kl->...ikjl',transition(RESPONSE_SUPPORT,P,TAUX),ymat).reshape(3,37,4,4)
            np.testing.assert_allclose(G[case],pred,atol=4e-15)
    # CTMC transition (not PER interpolation) limiting behavior and semigroup.
    nchecks=0
    for p in (1.e-12,1.e-6,.1,.5,.9,1-1.e-6,1-1.e-12):
        for tau in (.001,1.,250.,8000.,1.e9):
            pi=np.array([1-p,p]); pp=transition(RESPONSE_SUPPORT,p,tau)
            np.testing.assert_allclose(pi@pp,pi,atol=2.e-15)
            np.testing.assert_allclose(transition(40.,p,tau)@transition(50.,p,tau),pp,atol=3.e-15)
            if tau<1.:np.testing.assert_allclose(pp,np.broadcast_to(pi,(2,2)),atol=1e-15)
            if tau>1e8:np.testing.assert_allclose(pp,np.eye(2),atol=1e-7)
            nchecks+=1
    (HERE/'response_kernel_validation.json').write_text(json.dumps(dict(max_G_absolute_error=err,all_disabled_factorizations=True,ctmc_parameter_cases=nchecks),indent=2)+'\n')
    print('PASS independent response kernel contraction and inactive-source factorization; G max abs error',err,'CTMC parameter cases',nchecks)
if __name__=='__main__':main()
