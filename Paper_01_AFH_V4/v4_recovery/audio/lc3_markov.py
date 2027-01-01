from pathlib import Path
import sys, io, csv, json, hashlib, time, os
import numpy as np
from scipy.io import wavfile
if __package__:
    from .lc3_provenance import ARCHIVE_SHA256, verified_archive, decoder_provenance
else:
    from lc3_provenance import ARCHIVE_SHA256, verified_archive, decoder_provenance
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'trajectory_step3/replay'))
import common as C
sys.path.insert(0,str(ROOT/'review_gate/simulation/Paper_01_AFH/src'))
from afh.audio import NativeLC3, distortion
DEFAULT_ARCHIVE = HERE/'local_archive/Wireless_research/Paper01_Stage22_Audio_Evaluation_Results_v1.zip'
# Read authorized material in place, keeping the same digest check for both paths.
ARC = Path(os.environ.get('PAPER01_STAGE22_ARCHIVE', DEFAULT_ARCHIVE))
PREFIX='Stage22_LC3_Audio_Evaluation_v1/'
SCH=ROOT/'trajectory_step3/replay/tau8000/schedules.npz'
BANK=ROOT/'trajectory_step4/calibration/Q_eval_tau8000.npz'
PR=ROOT/'trajectory_step4/direct/stationary_prediction.json'
N=208; STARTS=(55,3055); POL=('B0','B2-A','B2-M','B5-R'); N_DRAW=512
PI=C.PI; T=C.transition(.1,8000,10000.); GAP=C.transition(.1,8000,6000.)
def sha(data): return hashlib.sha256(data).hexdigest()
def rowmul(a,m): return np.einsum('...i,...ij->...j',a,m,optimize=False)
def colmul(m,a): return np.einsum('...ij,...j->...i',m,a,optimize=False)
def codec_inputs():
    """Verify source and native decoder before the first packet is decoded."""
    meta={}; packets={}; clean={}
    with verified_archive(ARC) as z:
        codec = NativeLC3()
        provenance = decoder_provenance(codec)
        provenance["archive_sha256"] = ARCHIVE_SHA256
        for row in csv.DictReader(io.StringIO(z.read(PREFIX+'results/codec.csv').decode())):
            c=row['clip']; f=PREFIX+'results/audio/'+c+'/'
            raw=z.read(f+'original.wav')
            assert sha(raw)==row['source_sha256']
            pk=np.load(io.BytesIO(z.read(f+'packets.npy')),allow_pickle=False)
            assert pk.shape==(N,60) and pk.dtype==np.uint8 and sha(pk.tobytes())==row['encoded_sha256']
            for i,x in enumerate(csv.DictReader(io.StringIO(z.read(f+'packets.csv').decode()))):
                assert i==int(x['i']) and 10000*i==int(x['t_us']) and sha(pk[i].tobytes())==x['sha256']
            sr,old=wavfile.read(io.BytesIO(z.read(f+'clean.wav'))); assert sr==16000 and old.shape==(N*160,) and old.dtype==np.int16
            assert sha(old.astype('<i2').tobytes())==row['clean_pcm_sha256']
            ref=codec.decode(pk); assert np.array_equal(ref,codec.decode(pk))
            delta=np.max(np.abs(ref.astype(int)-old.astype(int)))
            packets[c]=pk;clean[c]=ref
            meta[c]={'source_sha256':row['source_sha256'],'packets_sha256':row['encoded_sha256'],
                'native_clean_sha256':sha(ref.astype('<i2').tobytes()),'archived_clean_sha256':row['clean_pcm_sha256'],
                'max_pcm_count_difference_old':int(delta),'clean_energy':float(np.sum(ref.astype(np.float64)**2)),
                'pcm_global_distortion_bound':float(np.sum(np.maximum((ref.astype(float)+32768)**2,(ref.astype(float)-32767)**2))/np.sum(ref.astype(float)**2))}
    return codec,packets,clean,meta,provenance
def all_codes():
    z=np.load(SCH); a=z['active']; assert a.shape==(7,3,3,32,6000) and z['policies'].tolist()==list(POL[1:])
    # 7 uid x 3 propagation phase x 4 policies x 32 starts x 2 windows x 208 events
    codes=np.empty((7,3,4,32,len(STARTS),N),np.uint32)
    pos=np.array(STARTS)[:,None]+np.arange(N); ct=(C.TRUTH[:,None,None]+pos[None,:,:])%65536
    for u in range(7):
        h=C.encode(C.plan_for(u+1,False))
        codes[u,:,0]=h[0,ct][None]
        for p in range(3):
            for m in range(3): codes[u,p,m+1]=h[a[u,p,m][:,pos],ct]
        print('plan',u+1,flush=True)
    return codes
def kernel_lut(f, active_codes):
    # Nonnegative two-slot factors. Evaluate only unique scheduled tuples.
    l=37**2; n=f.shape[0]; assert n==64
    a=np.einsum('bixy,bjyz->ijbxz',f[:,0],f[:,1],optimize=False).reshape(l,n,2,2)
    b=np.einsum('bixy,bjyz->ijbxz',f[:,2],f[:,3],optimize=False).reshape(l,n,2,2)@GAP
    masks=[np.ascontiguousarray(np.packbits(x.sum((2,3))>0,axis=1,bitorder='little')).view(np.uint64).ravel() for x in (a,b)]
    u,inv=np.unique(active_codes,return_inverse=True); live=np.flatnonzero((masks[0][u//l]&masks[1][u%l])!=0)
    out=np.zeros((len(u),2,2))
    for t in range(0,len(live),1024):
        v=live[t:t+1024]; h=u[v];out[v]=(a[h//l]@b[h%l]).mean(1)
    choose=np.random.default_rng(662).choice(len(u),min(500,len(u)),replace=False)
    hh=u[choose].astype(np.int64); hops=np.column_stack([(hh//37**s)%37 for s in (3,2,1,0)])
    ref=np.broadcast_to(np.eye(2),(len(hh),n,2,2)).copy()
    for slot in range(4):ref=ref@f[:,slot,hops[:,slot]].transpose(1,0,2,3)
    ref=(ref@GAP).mean(1)
    np.testing.assert_allclose(out[choose],ref,atol=3e-15,rtol=1e-13)
    assert np.min(out)>=0 and np.max(out-T)<1e-14
    print('unique',len(u),'potentially nonzero',len(live),flush=True)
    return out[inv].reshape(*active_codes.shape,2,2)
def episode_weights(L):
    # L [w, n, 2,2], J = P - L, prefix and suffix all successes.
    w,n=L.shape[:2]; J=T-L
    pre=np.zeros((w,n+1,2)); suf=np.ones((w,n+1,2));pre[:,0]=PI
    for i in range(n):
        pre[:,i+1]=rowmul(pre[:,i],J[:,i])
        suf[:,n-i-1]=colmul(J[:,n-i-1],suf[:,n-i])
    one=np.einsum('wti,wtij,wtj->wt',pre[:,:-1],L,suf[:,1:],optimize=False)
    two=np.einsum('wti,wtij,wtjk,wtk->wt',pre[:,:-2],L[:,:-1],L[:,1:],suf[:,2:],optimize=False)
    # Stable DP for ≥2, and for residual other than exactly adjacent double.
    u0=pre[:,0].copy(); recent=np.zeros((w,2)); old=recent.copy();pair=recent.copy();other=recent.copy();multi=recent.copy()
    for i in range(n):
        li,ji=L[:,i],J[:,i]
        other=rowmul(other,T)+rowmul(old+pair,li)
        pair=rowmul(pair,ji)+rowmul(recent,li)
        multi=rowmul(multi,T)+rowmul(old+recent,li)
        old=rowmul(old+recent,ji)
        recent=rowmul(u0,li);u0=rowmul(u0,ji)
    z=u0.sum(1); other=other.sum(1);multi=multi.sum(1)
    np.testing.assert_allclose(z+one.sum(1)+two.sum(1)+other,1,atol=5e-14,rtol=0)
    np.testing.assert_allclose(two.sum(1)+other,multi,atol=2e-14,rtol=1e-11)
    np.testing.assert_allclose(recent.sum(1)+old.sum(1),one.sum(1),atol=2e-14)
    return z,one,two,multi,other
def suffix(L):
    return_suffix=np.zeros((len(L),L.shape[1]+1,3,2))
    out=return_suffix; out[:,:,0,:]=1
    J=T-L
    for i in range(L.shape[1]-1,-1,-1):
        out[:,i,1]=colmul(J[:,i],out[:,i+1,1])+L[:,i].sum(-1)
        out[:,i,2]=colmul(J[:,i],out[:,i+1,2])+colmul(L[:,i],out[:,i+1,1])
    return out
def conditional_draw(L,w,rng):
    ix=rng.choice(len(w),N_DRAW,p=w/w.sum())
    K=L[ix]; J=T-K; suf=suffix(K); d=len(ix); rows=np.arange(d)
    u=suf[:,0,2]*PI; state=(rng.random(d)>=u[:,0]/u.sum(1)).astype(int)
    need=np.full(d,2); masks=np.zeros((d,K.shape[1]),bool)
    for t in range(K.shape[1]):
        a=J[rows,t,state]*suf[rows,t+1,need]
        b=K[rows,t,state]*suf[rows,t+1,np.maximum(0,need-1)]
        probs=np.concatenate([a,b],axis=1); den=probs.sum(1)
        assert np.all(den>0)
        v=rng.random(d)*den
        code=np.minimum(3,(v[:,None]>=np.cumsum(probs,axis=1)).sum(1))
        lost=code>=2;masks[:,t]=lost;state=code%2
        need=np.maximum(need-lost,0)
    assert (masks.sum(1)>=2).all()
    return ix,masks
def toy_qa():
    import itertools
    K=np.array([[[[.032,.015],[.013,.22]],[[.07,.006],[.025,.11]],[[.05,.01],[.03,.10]],[[.055,.015],[.02,.12]]]])
    assert (K<=T).all()
    z,one,two,m,o=episode_weights(K)
    d=np.zeros(5); exact_one=np.zeros(4);exact_pair=np.zeros(3)
    for mask in itertools.product((0,1),repeat=4):
        v=PI.copy()
        for i,lost in enumerate(mask):v=v@(K[0,i] if lost else T-K[0,i])
        p=v.sum();d[sum(mask)]+=p
        if sum(mask)==1:exact_one[mask.index(1)]+=p
        if sum(mask)==2:
            pos=np.flatnonzero(mask)
            if pos[1]-pos[0]==1:exact_pair[pos[0]]+=p
    np.testing.assert_allclose([z[0],m[0],o[0]], [d[0],d[2:].sum(),d[2:].sum()-exact_pair.sum()],rtol=1e-12)
    np.testing.assert_allclose(one[0],exact_one);np.testing.assert_allclose(two[0],exact_pair)
    np.testing.assert_allclose(suffix(K)[:,0,2]@PI,m)
    # In the adjacent double distribution, event kernels multiply in chrono order.
if __name__=='__main__':
    t=time.time(); toy_qa(); cfg=json.loads((HERE/'protocol.json').read_text());
    src=json.loads(PR.read_text())
    if C.sha(SCH) != src['schedule_sha256'] or C.sha(BANK) != src['eval_file_sha256']:
        raise ValueError('Schedule or held receiver bank differs from the stationary prediction')
    codec,pack,cln,meta,provenance=codec_inputs()
    print('verified inputs',json.dumps(provenance),flush=True)
    print('codec integrity',json.dumps(meta),flush=True)
    err1={};err2={}
    for c in pack:
        p,ref=pack[c],cln[c]; d=np.zeros(N); e=np.zeros(N-1)
        mask=np.zeros(N,bool)
        for i in range(N):mask[:]=False;mask[i]=True;d[i]=distortion(codec.decode(p,mask),ref)
        for i in range(N-1):mask[:]=False;mask[i:i+2]=True;e[i]=distortion(codec.decode(p,mask),ref)
        assert np.all(d>=0) and np.all(e>=0);err1[c]=d;err2[c]=e
        print('native single/double control',c,float(d.mean()),float(e.mean()),flush=True)
    np.savez_compressed(HERE/'codec_errors.npz',clips=list(pack),single=np.stack(list(err1.values())),adjacent=np.stack(list(err2.values())))
    codes=all_codes(); F=np.load(BANK)['F_high']; Ls=[]
    for ph in range(3):
        Ls.append(kernel_lut(F[ph],codes[:,ph]))
    # phase-major [3,7,4,32,2,208,2,2] to [policy, window, frame,2,2]
    LL=np.stack(Ls).transpose(2,0,1,3,4,5,6,7).reshape(4,-1,N,2,2); assert LL.shape==(4,1344,N,2,2)
    info=[]; out=[]; masks_all=[]
    rr=np.random.default_rng(cfg['seed'])
    for pol,K in zip(POL,LL):
        z,one,two,multi,other=episode_weights(K)
        np.testing.assert_allclose(suffix(K)[:,0,2]@PI,multi,rtol=2e-11,atol=2e-14)
        r=np.einsum('i,wtij->wt',PI,K); # sum j implicit
        pair=np.einsum('i,wtij,wtjk->wt',PI,K[:,:-1],K[:,1:])
        triple=np.einsum('i,wtij,wtjk,wtkl->wt',PI,K[:,:-2],K[:,1:-1],K[:,2:])
        rec={'policy':pol,'windows':len(K),'mean_marginal':float(r.mean()),'mean_adjacent_plugin':float(pair.mean()),'mean_triple_plugin':float(triple.mean()),'zero':float(z.mean()),'one':float(one.sum(1).mean()),'adjacent_only':float(two.sum(1).mean()),'multi':float(multi.mean()),'other':float(other.mean())}
        # conditional rare-event draws across windows with weights P(>=2)/sum
        ix,mask=conditional_draw(K,multi,rr)
        nloss=mask.sum(1); adj=(nloss==2)&(mask[:,1:]&mask[:,:-1]).any(1)
        masks_all.append(mask)
        rec['residual_draw_fraction']=float((~adj).mean());info.append(rec)
        for c in pack:
            exact=float(one.mean(0)@err1[c]+two.mean(0)@err2[c])
            d=np.zeros(N_DRAW)
            for i in np.flatnonzero(~adj):
                d[i]=distortion(codec.decode(pack[c],mask[i]),cln[c])
            corrected=d*multi.mean(); val=exact+corrected.mean(); se=corrected.std(ddof=1)/np.sqrt(N_DRAW)
            bound=other.mean()*meta[c]['pcm_global_distortion_bound']
            assert val>=exact and val>=0 and exact+bound+3e-14>=exact
            rec2={'policy':pol,'clip':c,'exact_single_adjacent':exact,'residual_mc':float(corrected.mean()),'residual_mc_se':float(se),'estimate':float(val),'deterministic_lower':exact,'deterministic_upper':float(exact+bound)}
            out.append(rec2)
        np.savez_compressed(HERE/f'conditional_masks_{pol}.npz',window=ix,masks=mask,adjacent_only=adj)
        print(pol,json.dumps(rec),flush=True)
    np.savez_compressed(HERE/'audio_event_kernels.npz',policies=POL,L=LL)
    with (HERE/'audio_results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0].keys());wr.writeheader();wr.writerows(out)
    with (HERE/'pattern_probabilities.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=info[0].keys());wr.writeheader();wr.writerows(info)
    result={'protocol':cfg,**provenance,'schedule_sha256':C.sha(SCH),'bank_sha256':C.sha(BANK),'codec_integrity':meta,'pattern_probabilities':info,'audio_results':out,'wall_s':time.time()-t}
    (HERE/'audio_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Finished',time.time()-t,flush=True)
