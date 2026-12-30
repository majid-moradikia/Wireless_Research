"""Exact enumerated short-grid robust bound, vectorized for reproducibility.
Test only synthetic path rewards; not the real waveform or map campaign.
"""
import itertools,csv,json
from pathlib import Path
import numpy as np
from trajectory_bounds import path_arrays,transition,transition_envelope
HERE=Path(__file__).resolve().parent
n=6; X,*_=path_arrays(n); N=len(X)
# end-state one-hot, exact path probabilities implicit in transition matrix.
end=np.eye(4)[2*X[:,0]+X[:,-1]]; weights=np.array([.2,.3,.5])
q=np.empty((3,3,N)); jumps=np.sum(X[:,1:]!=X[:,:-1],axis=1)
for b,k in itertools.product(range(3),range(3)):
    q[b,k]=np.clip(.08+.08*b+.035*k+.28*(X[:,0]==k%2)+.33*(X[:,-1]==b%2)
                   +.18*(jumps==k+1)-.16*(X[:,1]==X[:,-2]),0.,1.)
seqs=((0,1,2,0),(1,0,2,1),(2,2,1,0))
box=(.06,.15,1200.,3400.)
def K(M):
    w=np.prod(M[:,X[:,:-1],X[:,1:]],axis=2)
    return np.einsum('np,bkp,pj->nbkj',w,q,end,optimize=True).reshape(len(M),3,3,2,2)

def evaluate(K,pi,Pgap):
    out=np.zeros((len(pi),len(seqs),2))
    marginal=np.einsum('b,nbkij->nkij',weights,K,optimize=True)
    for j,seq in enumerate(seqs):
        w=np.broadcast_to(pi[:,None,:],(len(pi),3,2)).copy(); u=pi.copy()
        for k in seq:
            w=np.einsum('nbi,nbij,njl->nbl',w,K[:,:,k],Pgap,optimize=True)
            u=np.einsum('ni,nij,njl->nl',u,marginal[:,k],Pgap,optimize=True)
        out[:,j,0]=u.sum(1)
        out[:,j,1]=w.sum(2)@weights
    return out

def point(points):
    p=np.array([u[0] for u in points]);t=np.array([u[1] for u in points]);pi=np.stack([1-p,p],axis=1)
    Ms=np.array([transition(a,b,570/n) for a,b in points]); Pg=np.array([transition(a,b,430) for a,b in points])
    return evaluate(K(Ms),pi,Pg),Ms,Pg

def enclosures(boxes):
    L,U=np.array([transition_envelope(b,570/n) for b in boxes]).transpose(1,0,2,3)
    GL,GU=np.array([transition_envelope(b,430) for b in boxes]).transpose(1,0,2,3)
    piL=np.array([[1-b[1],b[0]] for b in boxes]);piU=np.array([[1-b[0],b[1]] for b in boxes])
    return np.maximum(evaluate(K(L),piL,GL),0.),np.minimum(evaluate(K(U),piU,GU),1.)

grid=list(itertools.product(np.linspace(box[0],box[1],33),np.linspace(box[2],box[3],33)))
values,Ms,Pg=point(grid); nominal,*_=point([(.1,2000.)]); observed_max=values.max(0)
Lm,Um=transition_envelope(box,570/n); Lg,Ug=transition_envelope(box,430)
assert np.all(Ms>=Lm-1e-14) and np.all(Ms<=Um+1e-14)
assert np.all(Pg>=Lg-1e-14) and np.all(Pg<=Ug+1e-14)
l,u=enclosures([box]); assert np.all(values>=l-1e-14) and np.all(values<=u+1e-14)
previous=np.ones((3,2)); rows=[]
for split in (1,2,4,8,16,32):
    ps=np.linspace(box[0],box[1],split+1);ts=np.linspace(box[2],box[3],split+1)
    boxes=[(ps[i],ps[i+1],ts[j],ts[j+1]) for i,j in itertools.product(range(split),repeat=2)]
    _,U=enclosures(boxes);worst=U.max(0)
    assert np.all(worst<=previous+1e-12) and np.all(worst>=observed_max-1e-12)
    previous=worst
    for j,seq in enumerate(seqs):
        for b,mode in enumerate(('iid_block','shared')):
            rows.append(dict(seq=str(seq),mode=mode,split=split,nominal=nominal[0,j,b],
                dense_grid_sample_max=observed_max[j,b],robust_upper=worst[j,b]))
    print("Split",split,"shared first sequence upper",worst[0,1],"evaluated grid lower",observed_max[0,1],flush=True)
# Cross-check vectorized contraction against elementary path enumeration
for m in (0,100,1088):
    p,tau=grid[m]; g=transition(p,tau,430); P=Ms[m]; pi=np.array([1-p,p])
    for i,seq in enumerate(seqs):
        v=0.
        for b,wb in enumerate(weights):
            w=pi.copy()
            for k in seq:
                A=np.zeros((2,2))
                for x,reward in zip(X,q[b,k]):
                    wt=reward
                    for a,z in zip(x[:-1],x[1:]):wt*=P[a,z]
                    A[x[0],x[-1]]+=wt
                w=w@A@g
            v+=wb*w.sum()
        assert abs(v-values[m,i,1])<1e-13
# Proposal: normalized entrywise upper transition matrix, exact path weights.
rp=Um.sum(1); V=Um/rp[:,None]
assert np.allclose(V.sum(1),1.)
probs=np.prod(V[X[:,:-1],X[:,1:]],axis=1); wts=np.prod(rp[X[:,:-1]],axis=1)
assert np.max(np.abs(probs*wts-np.prod(Um[X[:,:-1],X[:,1:]],axis=1)))<1e-15
_,real=transition_envelope(box,.125)
summary={'paths_per_initial_union':N,'parameter_grid_points':len(grid),'sequences':len(seqs),'block_laws':2,
     'parameter_box':box,'nominal_shared_first':nominal[0,0,1],'nominal_iid_first':nominal[0,0,0],
     'evaluated_worst_first_shared':observed_max[0,1], 'upper_first_shared_split32':previous[0,1],
     'max_4560_step_envelope_proposal_weight':float(np.max(real.sum(1))**4560)}
(HERE/'robust_grid_summary.json').write_text(json.dumps(summary,indent=2))
with (HERE/'robust_envelope_validation.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print("PASS 1089 parameter grid points, three sequences, two block laws, 6 nested partitions, direct enumeration parity.")
