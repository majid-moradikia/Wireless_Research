"""Numerical author QA of V4 reliability/robustness formulas, no prior writes.
Execute from any directory. No protected or external content used.
"""
from __future__ import annotations
import itertools,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.special import iv
from scipy.integrate import quad
from scipy.stats import beta
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
rng=np.random.default_rng(630184)
one=np.ones(2); W=570.; T=1000.; ISO=10000.; S=4; D=(S-1)*T+W
def pi(p):return np.array([1-p,p])
def tr(p,tau,d):
    a=-np.expm1(-d/tau)
    return np.array([[1-p*a,p*a],[(1-p)*a,1-(1-p)*a]])
def env(box,d):
    pl,pu,tl,tu=box; al=-np.expm1(-d/tu); ah=-np.expm1(-d/tl)
    return np.array([[1-pu*ah,pl*al],[(1-pu)*al,1-(1-pl)*ah]]),np.array([[1-pl*al,pu*ah],[(1-pl)*ah,1-(1-pu)*al]])
def TV(box,p,t):
    pl,pu,tl,tu=box; l=p/t;m=(1-p)/t
    ap=max(abs(pl-p),abs(pu-p))
    al=max(abs(pl/tu-l),abs(pu/tl-l))
    am=max(abs((1-pu)/tu-m),abs((1-pl)/tl-m))
    return -np.expm1(np.log1p(-ap)-(al+am)*D)
def atom_and_d(p,t):
    atoms=np.exp(-np.array([p,1-p])*W/t)
    dyn=tr(p,t,W)-np.diag(atoms)
    assert dyn.min()>=-1e-15
    return atoms,dyn
def reconstruct_g(q,p,t):
    atoms,d=atom_and_d(p,t); out=np.zeros(q.shape[:-1]+(2,2))
    for x,y in itertools.product(range(2),repeat=2):
        out[...,x,y]=d[x,y]*q[...,2+2*x+y]
        if x==y:out[...,x,y]+=atoms[x]*q[...,x]
    return out
def Seq(F,seq,p):
    z=np.broadcast_to(np.eye(2),(F.shape[0],2,2)).copy()
    for i,k in enumerate(seq):z=z@F[:,i,k]
    return (pi(p)@z@one).mean()
def endpoints():
    maxe=0
    for p,tau,w,k in itertools.product([.02,.1,.47,.98],[.025,.25,2.,8.,100.],[.07,.56,1.5],[-2.3,.7,0.]):
        a=p*w/tau;c=(1-p)*w/tau
        def psi(u):
            z=a*c*u*(1-u); r=2*np.sqrt(z); B=iv(1,r)/np.sqrt(z) if z>0 else 1.
            E=np.exp(-a*(1-u)-c*u)
            return E*np.array([[a*c*(1-u)*B,a*iv(0,r)],[c*iv(0,r),a*c*u*B]])
        mat=np.diag([np.exp(-a),np.exp(-c+k)])
        for x,y in itertools.product(range(2),repeat=2):
            mat[x,y]+=quad(lambda u:np.exp(k*u)*psi(u)[x,y],0,1,epsabs=1e-12,epsrel=1e-12)[0]
        Q=np.array([[-a,a],[c,-c]])
        expected=expm(Q+np.diag([0,k]))
        maxe=max(maxe,np.max(np.abs(mat-expected)))
    assert maxe<3e-12
    return float(maxe)
def full_qa():
    nneg=npos=0; maxe=0.; maxineq=0.; ncase=2000
    for _ in range(ncase):
        p=rng.uniform(.02,.98);ta=rng.uniform(300,10000); m=rng.integers(1,8)
        x=tr(p,ta,W);tail=tr(p,ta,T-W); gs=x[None]*rng.uniform(size=(m,2,2)); fs=gs@tail
        o=pi(p); q=gs.sum(2)@o;d=gs.sum(2);chi=np.exp(-(T-W)/ta);dv=d[:,1]-d[:,0]
        l=q+chi*np.minimum(-p*dv,(1-p)*dv);u=q+chi*np.maximum(-p*dv,(1-p)*dv)
        z=o.copy()
        for f in fs:z=z@f
        r=z@one;iid=np.prod(q)
        lo=q[0]*np.prod(l[1:]);hi=q[0]*np.prod(u[1:]);ratlo=(1-chi)**(m-1)*iid;rathi=(1+chi*(1/min(p,1-p)-1))**(m-1)*iid
        maxineq=max(maxineq,lo-r,r-hi,ratlo-r,r-rathi)
        if m>1:
            exact=o@gs[0]@tail@gs[1]@one-q[0]*q[1]
            ee=o@gs[0]/o
            expr=p*(1-p)*chi*(ee[1]-ee[0])*dv[1]
            maxe=max(maxe,abs(exact-expr)); nneg+=exact<0;npos+=exact>0
    assert maxe<1e-13 and maxineq<1e-13 and nneg>0 and npos>0
    return dict(ncase=ncase,negative=nneg,positive=npos,max_covariance_error=maxe,max_violation=maxineq)
def finite_event_test(Ks,p,t):
    L=Ks@tr(p,t,ISO-D); P=tr(p,t,ISO);J=P-L;n=len(L);o=pi(p)
    assert np.min(J)>=0
    counts=np.zeros(n+1); hits=np.zeros(n+2); pair=np.zeros((n,n)); window=np.zeros(n+2)
    patternmasses=[]
    for pattern in itertools.product([0,1],repeat=n):
        row=o.copy()
        for i,y in enumerate(pattern): row=row@(L[i] if y else J[i])
        mass=row@one;counts[sum(pattern)]+=mass; patternmasses.append(mass)
        for i in range(n):
            for m in range(i+1,n): pair[i,m]+=mass*pattern[i]*pattern[m]
        for b in range(1,n+1):
            nw=sum(all(pattern[i:i+b]) for i in range(n-b+1))
            window[b]+=mass*nw;hits[b]+=mass*(nw>0)
    a=np.zeros((n+1,2));a[0]=o
    for i in range(n):
        tmp=a@J[i];tmp[1:]+=a[:-1]@L[i];a=tmp
    err=max(np.max(np.abs(a.sum(1)-counts)),abs(counts.sum()-1))
    risk=o@L@one
    vari=np.sum(risk*(1-risk))
    for i in range(n):
        for m in range(i+1,n):
            g=(m-i)*ISO-D; joint=o@Ks[i]@tr(p,t,g)@Ks[m]@one
            cov=p*(1-p)*np.exp(-g/t)*np.diff(o@Ks[i]/o)[0]*np.diff(Ks[m]@one)[0]
            err=max(err,abs(joint-pair[i,m]),abs(joint-risk[i]*risk[m]-cov))
            vari+=2*cov
            q=risk[i]*risk[m];chi=np.exp(-g/t)
            assert (1-chi)*q-1e-14<=joint<=(1+chi*(1/min(p,1-p)-1))*q+1e-14
    err=max(err,abs(vari-((np.arange(n+1)-np.arange(n+1)@counts)**2)@counts))
    for b in range(1,n+2):
        w=np.zeros((b,2));w[0]=o;hit=0.
        for i in range(n):
            hit+=w[-1]@L[i]@one
            tmp=np.zeros_like(w);tmp[0]=w.sum(0)@J[i];tmp[1:]=w[:-1]@L[i];w=tmp
        wcount=0
        for i in range(n-b+1):
            z=o.copy()
            for l in L[i:i+b]:z=z@l
            wcount+=z@one
        err=max(err,abs(hit-hits[b]),abs(wcount-window[b]),abs(hit-(1-w.sum())))
    return err
def test_count_actual():
    ncase=20;maxe=0.
    for _ in range(ncase):
        p=rng.uniform(.05,.95);t=rng.uniform(300,12000)
        # alternate arbitrary gate-sensitive heterogeneous event kernels
        ks=[]
        for n in range(7):
            g=tr(p,t,W)[None]*rng.uniform(size=(4,2,2)); z=np.eye(2)
            for i in range(3):z=z@g[i]@tr(p,t,T-W)
            ks.append(z@g[-1])
        maxe=max(maxe,finite_event_test(np.array(ks),p,t))
    bank=np.load(ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz')
    G=reconstruct_g(bank['Q_high'],.1,8000.)
    F=bank['F_high']; assert np.allclose(G@tr(.1,8000.,T-W),F,atol=3e-15)
    max_actual=0.
    for pidx in range(3):
        for _ in range(10):
            kernels=[]
            for n in range(7):
                h=rng.choice(np.flatnonzero(bank['active']),size=4)
                z=np.broadcast_to(np.eye(2),(64,2,2)).copy()
                for s in range(3):z=z@F[pidx,:,s,h[s]]
                kernels.append((z@G[pidx,:,3,h[3]]).mean(0))
            max_actual=max(max_actual,finite_event_test(np.array(kernels),.1,8000.))
    assert max(maxe,max_actual)<2e-13
    return dict(toy_count_run_tests=ncase,toy_max_abs_error=maxe,actual_held_paths=30,actual_max_abs_error=max_actual)
def cp(e,n,alpha,C):
    a=alpha/(2*C)
    # vectorize boundary handling without NaNs
    pairs,inv=np.unique(np.stack([e.ravel(),n.ravel()],axis=1),axis=0,return_inverse=True)
    es,ns=pairs.T
    lo=np.zeros(len(es));hi=np.ones(len(es))
    mid=es>0;lo[mid]=beta.ppf(a,es[mid],ns[mid]-es[mid]+1)
    mid=es<ns;hi[mid]=beta.isf(a,es[mid]+1,ns[mid]-es[mid])
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert np.all(lo<=es/ns) and np.all(es/ns<=hi)
    return lo[inv].reshape(e.shape),hi[inv].reshape(e.shape)
def robust_toy():
    # six sampled steps per support, arbitrary gate rewards, three block types
    paths=np.array(list(itertools.product([0,1],repeat=7))); prev=paths[:,:-1]; nex=paths[:,1:]; ij=2*paths[:,0]+paths[:,-1]
    q=rng.uniform(size=(3,3,len(paths)))
    seqs=[(0,1,2,0),(1,0,2,1),(2,2,1,0)]; ws=np.array([.2,.3,.5]);dt=W/6
    def risk(M,tail,o):
        w=np.prod(M[prev,nex],axis=1);G=np.zeros((3,3,2,2))
        for b,k in itertools.product(range(3),range(3)):G[b,k]=np.bincount(ij,weights=w*q[b,k],minlength=4).reshape(2,2)
        F=G@tail;out=[]
        for seq in seqs:
            z=o[None,:]+np.zeros((3,2))
            for k in seq:z=np.einsum('bi,bij->bj',z,F[:,k])
            out.append((z@one)@ws)
        return np.array(out)
    box=(.06,.15,1200.,3400.)
    # dense exact finite sample of parameter values; not a continuum certificate
    dense=[]
    for p,t in itertools.product(np.linspace(box[0],box[1],17),np.linspace(box[2],box[3],17)):
        dense.append(risk(tr(p,t,dt),tr(p,t,T-W),pi(p)))
    dense=np.array(dense);rmax=dense.max(0)
    nominal=risk(tr(.1,2000,dt),tr(.1,2000,T-W),pi(.1))
    assert np.all(dense<=nominal+TV(box,.1,2000)+1e-14)
    levels=[];last=np.ones(3)
    for d in [1,2,4,8,16]:
        p=np.linspace(box[0],box[1],d+1);t=np.linspace(box[2],box[3],d+1)
        us=[];ls=[]
        for i,j in itertools.product(range(d),repeat=2):
            b=(p[i],p[i+1],t[j],t[j+1]);lo,hi=env(b,dt);loT,hiT=env(b,T-W)
            l=risk(lo,loT,np.array([1-b[1],b[0]]));u=np.minimum(1,risk(hi,hiT,np.array([1-b[0],b[1]])))
            pc=(b[0]+b[1])/2;tc=(b[2]+b[3])/2;v=risk(tr(pc,tc,dt),tr(pc,tc,T-W),pi(pc))
            assert np.all(l<=v+1e-14) and np.all(v<=u+1e-14)
            us.append(u);ls.append(v)
        U=np.max(us,0);L=np.max(ls,0);assert np.all(U<=last+1e-13) and np.all(U>=rmax-1e-12)
        last=U;levels.append(dict(parts=d,upper=U.tolist(),sampled_lower=L.tolist()))
    _,h=env(box,dt);s=h.sum(1);v=h/s[:,None];weight=np.prod(s[prev],1)
    err=np.max(np.abs(np.prod(v[prev,nex],1)*weight-np.prod(h[prev,nex],1)))
    assert err<1e-14
    return dict(grid_points=len(dense),levels=levels,sampled_grid_max=rmax.tolist(),proposal_max_abs_error=float(err))
def weighted_sens():
    base=ROOT/'trajectory_step4/calibration';bk=np.load(base/'Q_eval_tau8000.npz');raw=np.load(base/'dynamic_eval_tau8000.npz')
    e=bk['counts_high'];n=bk['n_high'];q=bk['Q_high'];F=bk['F_high']
    assert np.all(e/n==q)
    atoms0,d0=atom_and_d(.1,8000.);G=reconstruct_g(q,.1,8000.)
    np.testing.assert_allclose(G@tr(.1,8000.,T-W),F,atol=2e-15,rtol=2e-13)
    j=raw['jumps'];errs=raw['errors_active'];assert errs.shape==(3,64,4,37,4,64)
    assert j.shape[:4]==(64,4,4,64)
    a=np.isfinite(j);jcount=a.sum(-1);assert jcount.min()>=1
    t0=np.zeros_like(jcount,float);t1=t0.copy();n01=jcount.copy();n10=jcount.copy()
    for z in range(4):
        x,y=divmod(z,2);nj=jcount[:,:,z,:]; assert np.all((x+nj)%2==y)
        n01[:,:,z,:]=(nj+(1-x))//2; n10[:,:,z,:]=(nj+x)//2
        start=np.zeros_like(nj,float);state=np.full(nj.shape,x)
        for k in range(j.shape[-1]):
            stop=np.minimum(j[:,:,z,:,k],W);stop=np.maximum(stop,start)
            duration=stop-start
            t0[:,:,z,:]+=duration*(state==0);t1[:,:,z,:]+=duration*(state==1)
            state=np.where(np.isfinite(j[:,:,z,:,k]),1-state,state);start=stop
        t0[:,:,z,:]+=(W-start)*(state==0);t1[:,:,z,:]+=(W-start)*(state==1)
    assert np.max(np.abs(t0+t1-W))<1e-12 and np.all(n01+n10==jcount)
    # Dynamic errors from original frozen trials: reweight only the CTMC, not payload/noise.
    active=bk['active']; inactive=~active
    assert np.array_equal(raw['active'],active)
    def reweight(p,t):
        lam=p/t;mu=(1-p)/t
        l0=.1/8000.;m0=.9/8000.
        weights=np.exp(n01*np.log(lam/l0)+n10*np.log(mu/m0)-(lam-l0)*t0-(mu-m0)*t1)
        # Reorder to (block, slot, stratum, trial), broadcast phase/channel dimensions
        w=weights[None,:,:,None,:,:]
        arr=np.zeros_like(G)
        at,dy=atom_and_d(p,t)
        for x,y in itertools.product(range(2),repeat=2):
            z=2*x+y
            arr[...,x,y]=d0[x,y]*np.mean((w*errs)[...,z,:],axis=-1)
            if x==y:arr[...,x,y]+=at[x]*q[...,x]
        # Inactive channels use pure thermal atom estimate and exact transport weights.
        arr[...,inactive,:,:]=q[...,inactive,0,None,None]*tr(p,t,W)
        return arr@tr(p,t,T-W),float(weights.max())
    ff,m=reweight(.1,8000.)
    np.testing.assert_allclose(ff,F,atol=2e-15,rtol=2e-13)
    # Pre-existing phase-1 diagnostic cases from archived Step3 direct validation.
    cases=[('strong repeated',(2,2,2,2)),('quiet repeated',(30,30,30,30)),('mixed',(2,30,30,2))]
    rows=[]
    for p,t in itertools.product([.08,.10,.12],[6000.,8000.,10000.]):
        fs,mw=reweight(p,t)
        for label,h in cases:
            r=Seq(fs[0],h,p)
            rows.append(dict(case=label,hops=h,p=p,tau_us=t,modeled_weighted_risk=r,max_weight=mw))
    # Simultaneous bank-level nominal CP bounds, including all chosen link phases/cells.
    C=e.size;lo,hi=cp(e,n,.05,C)
    Flo=reconstruct_g(lo,.1,8000.)@tr(.1,8000.,T-W);Fhi=reconstruct_g(hi,.1,8000.)@tr(.1,8000.,T-W)
    assert np.all(Flo<=F+2e-15) and np.all(F<=Fhi+2e-15)
    box=(.08,.12,6000.,10000.)
    cp_rows=[]
    for label,h in cases:
        nominal=Seq(F[0],h,.1);lower=Seq(Flo[0],h,.1);upper=Seq(Fhi[0],h,.1)
        robust_hi=min(1,upper+TV(box,.1,8000.));assert 0<=lower<=nominal<=upper<=1
        cp_rows.append(dict(case=label,hops=h,nominal=nominal,bank_cp_lower=lower,bank_cp_upper=upper,bank_box_lower=lower,bank_box_upper=robust_hi))
    return dict(rows=rows,cp_rows=cp_rows,C=int(C),weights_scope='all 64 held blocks 4 slots 4 dynamic strata 64 accepted paths',box=box,
                tv_radius=TV(box,.1,8000.),block_population_radius=math.sqrt(math.log(2*3*37**4/.05)/(2*64)),
                nominal_weighted_kernel_max_abs_error=float(np.max(np.abs(ff-F))),
                max_jumps=int(jcount.max()),source_sha256={x:hashlib.sha256((base/x).read_bytes()).hexdigest() for x in ['Q_eval_tau8000.npz','dynamic_eval_tau8000.npz']})
def main():
    results={}
    results['occupation_feynman_kac_max_abs_error']=endpoints();print('occupation PASS',results['occupation_feynman_kac_max_abs_error'],flush=True)
    results['intra_event']=full_qa();print('sign-free PASS',results['intra_event'],flush=True)
    results['inter_event']=test_count_actual();print('count/run/covariance PASS',results['inter_event'],flush=True)
    results['robust_toy']=robust_toy();print('box enclosure PASS',results['robust_toy'],flush=True)
    results['actual_reweight_and_cp']=weighted_sens();print('actual reference parity',results['actual_reweight_and_cp']['nominal_weighted_kernel_max_abs_error'],flush=True)
    print('Actual fixed tuples nominal intervals',results['actual_reweight_and_cp']['cp_rows'],flush=True)
    (HERE/'validation.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
if __name__=='__main__':main()
