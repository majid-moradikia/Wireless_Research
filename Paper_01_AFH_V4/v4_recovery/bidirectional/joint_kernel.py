"""Conditioned shared DATA block, independent fresh response block 12-state model.
Row vector payload order U,R,C; RF order (X,Y): 00,01,10,11.
"""
from receiver import *
import json,itertools
OLDQ=ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz'
PI=np.array([.9,.1]); PIZ=np.kron(PI,PI)
FORWARD=np.load(OLDQ)

def data_kernel(scenario,p):
    """Return support-only failure/success B,S,K,4,4, not V3's tailed F."""
    q=FORWARD['Q_high'][p] # B,4,37,6
    C=components(DATA_SUPPORT,P,TAUX)
    gx=np.einsum('...z,xzy->...xy',q,C,optimize=False)
    if scenario in (0,2):gx=q[...,0,None,None]*transition(DATA_SUPPORT,P,TAUX)
    gy=transition(DATA_SUPPORT,P,TAUY)
    Df=np.einsum('...ij,kl->...ikjl',gx,gy,optimize=False).reshape(*gx.shape[:-2],4,4)
    Ds=Pz(DATA_SUPPORT)-Df
    assert min(Ds.min(),Df.min())>=-1e-15
    np.testing.assert_allclose(Df+Ds,np.broadcast_to(Pz(DATA_SUPPORT),Df.shape),atol=3e-15)
    # Recover forward-only tailed F by exact chronology for enabled case.
    if scenario in (1,3):np.testing.assert_allclose(gx@transition(SE-DATA_SUPPORT,P,TAUX),FORWARD['F_high'][p],atol=3e-15,rtol=2e-13)
    return Df@Pz(GAP_DA),Ds@Pz(GAP_DA)

def reverse_kernel(scenario,p):
    G=np.load(HERE/'response_calibration.npz')['G'][scenario,p]
    S=Pz(RESPONSE_SUPPORT)-G
    assert min(S.min(),G.min())>=-1e-15
    return G@Pz(GAP_AD),S@Pz(GAP_AD),Pz(RESPONSE_SUPPORT+GAP_AD)

def marked_parts(scenario,phase,alpha):
    """Return primitive kernels with B,S,K,4,4 dimensions."""
    Df,Ds=data_kernel(scenario,phase)
    Af,As,Pc=reverse_kernel(scenario,phase)
    # Df0 = failed DATA and no generated response (conditional recognition).
    fail_no=(1-alpha)*Df@Pc
    fail_Af=alpha*Df@Af
    fail_As=alpha*Df@As
    succ_Af=Ds@Af
    succ_As=Ds@As
    Pzse=Pz(SE)
    # Df with tail exactly reconstructs forward product independent of alpha.
    f=fail_no+fail_Af+fail_As
    np.testing.assert_allclose(f+succ_Af+succ_As,np.broadcast_to(Pzse,f.shape),atol=3e-15)
    generation=fail_Af+fail_As+succ_Af+succ_As
    return dict(fail_no=fail_no,fail_Af=fail_Af,fail_As=fail_As,succ_Af=succ_Af,succ_As=succ_As,un=fail_no+fail_Af+fail_As,
        ur=succ_Af,uc=succ_As,rr=fail_no+fail_Af+succ_Af,rc=fail_As+succ_As,generation=generation.sum(-1),absorbed=Pzse)

def pgf_matrix(parts,b,s,k,u,v,w):
    """Payload-first 12-state marked transfer matrix evaluated at u,v,w."""
    M=np.zeros((3,4,3,4),dtype=np.result_type(u,v,w,float))
    g=lambda x:parts[x][b,s,k]
    M[0,:,0,:]=u*(g('fail_no')+w*(g('fail_Af')+g('fail_As')))
    M[0,:,1,:]=u*w*g('succ_Af')
    M[0,:,2,:]=u*w*g('succ_As')
    M[1,:,1,:]=u*v*(g('fail_no')+w*(g('fail_Af')+g('succ_Af')))
    M[1,:,2,:]=u*v*w*(g('fail_As')+g('succ_As'))
    M[2,:,2,:]=parts['absorbed']
    return M.reshape(12,12)

METRICS=('miss','unconfirmed','data','dup','response','anydup')
def metrics(parts,h,batch=256,return_blocks=False):
    """B-averaged per-position moments; no event-path samples are observed.
       h is (n,S), each row one fixed ordered hop sequence.
    """
    h=np.asarray(h,int); assert h.ndim==2 and h.shape[1]==4
    nb=parts['ur'].shape[0];vals=[]
    for lo in range(0,len(h),batch):
        hh=h[lo:lo+batch];n=len(hh)
        U=np.broadcast_to(PIZ,(n,nb,4)).copy();R=np.zeros_like(U);C=np.zeros_like(U)
        u0=U.copy();r0=R.copy();c0=C.copy()
        t=np.zeros((n,nb));d=np.zeros_like(t);a=np.zeros_like(t)
        for s in range(4):
            k=hh[:,s]
            f=lambda key:parts[key][:,s,k].transpose(1,0,2,3)
            mul=lambda x,y:np.einsum('nbi,nbij->nbj',x,y,optimize=False)
            t+=(U+R).sum(-1);d+=R.sum(-1)
            a+=np.einsum('nbi,nbi->nb',U+R,parts['generation'][:,s,k].transpose(1,0,2),optimize=False)
            un,ur,uc,rr,rc=(f(key) for key in ('un','ur','uc','rr','rc'))
            # U,R,C evolve on same exogenous Markov path conditional on block.
            C=C@parts['absorbed']+mul(U,uc)+mul(R,rc)
            R=mul(U,ur)+mul(R,rr);U=mul(U,un)
            # Marginal process restricted to zero prior duplicates; any
            # pre-opportunity R transition would emit duplicate so censor it.
            c0=c0@parts['absorbed']+mul(u0,uc)
            r0=mul(u0,ur);u0=mul(u0,un)
            np.testing.assert_allclose((U+R+C).sum(-1),1.,atol=1e-14,rtol=0)
        miss=U.sum(-1);unc=(U+R).sum(-1)
        anydup=np.clip(1-(u0+r0+c0).sum(-1),0.,1.)
        assert (t>=1-1e-14).all() and (t<=4+1e-14).all() and (d<=t-1+1e-14).all() and (a<=t+1e-14).all()
        raw=np.stack((miss,unc,t,d,a,anydup),axis=-1);vals.append(raw if return_blocks else raw.mean(1))
    return np.vstack(vals)

def mark_branches(parts,b,s,k):
    """Individual marked branch matrices; independent check / exact count DP."""
    # Source, target, data, dup, response, transition block.
    aa=lambda key:parts[key][b,s,k]
    return [(0,0,1,0,0,aa('fail_no')),
            (0,0,1,0,1,aa('fail_Af')+aa('fail_As')),
            (0,1,1,0,1,aa('succ_Af')),
            (0,2,1,0,1,aa('succ_As')),
            (1,1,1,1,0,aa('fail_no')),
            (1,1,1,1,1,aa('fail_Af')+aa('succ_Af')),
            (1,2,1,1,1,aa('fail_As')+aa('succ_As')),
            (2,2,0,0,0,parts['absorbed'])]

def enumerate_counts(parts,h,b):
    """Exact polynomial coefficient propagation, independent of reward recursion."""
    x={(0,0,0,0):PIZ}
    for s,k in enumerate(h):
        dest={}
        for i,j,t,d,a,M in mark_branches(parts,b,s,k):
            for (payload,T,D,A),old in x.items():
                if i!=payload:continue
                key=(j,T+t,D+d,A+a)
                dest[key]=dest.get(key,np.zeros(4))+old@M
        x=dest
    agg={k:v.sum() for k,v in x.items()};np.testing.assert_allclose(sum(agg.values()),1.,atol=2e-14)
    vec=np.array([sum(v for k,v in agg.items() if k[0]==0),
        sum(v for k,v in agg.items() if k[0]<2),
        sum(k[1]*v for k,v in agg.items()),
        sum(k[2]*v for k,v in agg.items()),
        sum(k[3]*v for k,v in agg.items()),
        sum(v for k,v in agg.items() if k[2]>0)])
    d=np.bincount([k[2] for k in agg],weights=list(agg.values()),minlength=4)
    return vec,d,agg

def duplicate_tail(parts,h,b,r):
    assert r>=1 and r<len(h)
    tot=0.
    for j in range(len(h)-r):
        q=PIZ.copy()
        for s in range(j):q=q@parts['un'][b,s,h[s]]
        q=q@parts['ur'][b,j,h[j]]
        for s in range(j+1,j+r):q=q@parts['rr'][b,s,h[s]]
        tot+=q.sum()
    return tot

def tests():
    rng=np.random.default_rng(394631); worst=0.
    # Independent count-augmented enumeration, polynomial evaluation, duplicate
    # tail and receiver invariance check. All physical scenario/phase/alpha.
    for scenario in range(4):
        for phase in range(3):
            for alpha in ALPHAS:
                parts=marked_parts(scenario,phase,alpha)
                h=rng.integers(0,37,4).tolist()
                b=int(rng.integers(0,64))
                block={k:(v[b:b+1] if k!='absorbed' else v) for k,v in parts.items()}
                ref,pmf,agg=enumerate_counts(parts,h,b)
                got=metrics(block,np.array([h]))[0]
                np.testing.assert_allclose(got,ref,atol=2e-14)
                worst=max(worst,abs(got-ref).max())
                for r in range(1,4):np.testing.assert_allclose(duplicate_tail(parts,h,b,r),pmf[r:].sum(),atol=3e-15)
                # complex PGF checks via independent polynomial coefficients
                u,v,w=.8+.03j,.63-.04j,.95-.07j;z=np.r_[PIZ,np.zeros(8)]
                for s,k in enumerate(h):
                    M=pgf_matrix(parts,b,s,k,1,1,1)
                    np.testing.assert_allclose(M.sum(1),1.,atol=3e-15)
                    assert M.min()>=-1e-15
                    z=z@pgf_matrix(parts,b,s,k,u,v,w)
                refpg=sum(vv*u**k[1]*v**k[2]*w**k[3] for k,vv in agg.items())
                np.testing.assert_allclose(z.sum(),refpg,atol=4e-15)
                if scenario in (1,3):
                    z=PI.copy()
                    for s,k in enumerate(h):z=z@FORWARD['F_high'][phase,b,s,k]
                    np.testing.assert_allclose(got[0],z.sum(),atol=2e-15)
    # Sensitivities of recognition: sample many fixed tuples and conditional
    # calibrated matrix law; the duplicate mean and unconfirmed cannot increase.
    h=rng.integers(0,37,(48,4))
    out=[metrics(marked_parts(3,0,a),h) for a in ALPHAS]
    np.testing.assert_allclose(out[0][:,0],out[-1][:,0],atol=2e-15)
    for k in (1,2,3):
        assert (out[0][:,k]+3e-14>=out[1][:,k]).all() and (out[1][:,k]+3e-14>=out[2][:,k]).all()
    np.testing.assert_allclose(out[0][:,5],out[-1][:,5],atol=3e-15)
    print("PASS direct count DP, joint PGF evaluation, duplicate tails, reward means, U marginal, monotone recognition sensitivity. max abs",worst)
if __name__=='__main__':tests()
