"""Exact sparsity-accelerated independent primary-only evaluation; does not change the contract."""
from adjacent_erasure import *

def sparse_lut(f,active_codes,seed):
    n=len(f);assert n==32
    left=np.einsum('bixy,bjyz->ijbxz',f[:,0],f[:,1],optimize=False).reshape(L,n,2,2)
    right=np.einsum('bixy,bjyz->ijbxz',f[:,2],f[:,3],optimize=False).reshape(L,n,2,2)@EXTRA
    # Nonnegative entries; if no block has potentially nonzero left/right
    # components, the corresponding product is *exactly* zero for every b.
    masks=[np.ascontiguousarray(np.packbits(x.sum((2,3))>0,axis=1,bitorder='little')).view(np.uint32).ravel() for x in (left,right)]
    rng=np.random.default_rng(seed)
    hh=np.vstack((rng.integers(0,37,(4096,4)),np.arange(37).reshape(-1,1).repeat(4,axis=1)))
    verify=C.encode(hh)
    active=np.unique(np.r_[active_codes,verify]);a=active//L;b=active%L; kept=(masks[0][a]&masks[1][b])!=0
    live=active[kept]; result=np.zeros((L*L,2,2));
    for t in range(0,len(live),1024):
        v=live[t:t+1024]; result[v]=(left[v//L]@right[v%L]).mean(1)
    ref=np.broadcast_to(np.eye(2),(len(hh),n,2,2)).copy()
    for s in range(4):ref=ref@f[:,s,hh[:,s]].transpose(1,0,2,3)
    ref=(ref@EXTRA).mean(1)
    np.testing.assert_allclose(result[verify],ref,atol=2e-15,rtol=1e-13)
    assert np.all(result>=0) and np.max(result-C.transition(.1,8000,10000.))<=2e-15
    print('sparse parity verified',len(active),'eligible', len(live),'potentially nonzero',flush=True)
    return (np.einsum('x,hxy->hy',PI,result,optimize=False),result.sum(-1))

if __name__=='__main__':
    st=time.monotonic();p=json.loads(PRED.read_text()); assert sha(SCH)==p['schedule_sha256']==sha(OLD) and sha(BANK)==p['eval_file_sha256']
    z=np.load(BANK); assert z['F_high'].shape==(3,64,4,37,2,2)
    ss=np.load(SCH);a=ss['active']; assert a.shape==(7,3,3,32,N) and ss['policies'].tolist()==list(POL)
    codes=np.empty(a.shape,np.uint32)
    for u in range(7):
        plan=C.encode(C.plan_for(u+1,False));codes[u]=plan[a[u],C.INDICES];print('uid',u+1,'elapsed',round(time.monotonic()-st,2),flush=True)
    rows=[]
    for phase in range(3):
        h=codes[:,phase]; active=np.unique(h); f=z['F_high'][phase]
        ka=sparse_lut(f[:32],active,90145+phase);kb=sparse_lut(f[32:],active,90245+phase)
        for u in range(7):
            for m,policy in enumerate(POL):
                for j in range(32):
                    d=metrics(ka,kb,h[u,m,j]);rows.append({'law':PRIMARY,'UID':u+1,'phase':phase+1,'policy':policy,'initial_index':j,'initial_counter':int(C.TRUTH[j]),'offered_events':N,'adjacent_opportunities':N-1,**ratios(d)})
        del ka,kb
        print('phase',phase+1,'elapsed',round(time.monotonic()-st,2),flush=True)
        write_csv(HERE/'primary_sparse_sessions_partial.csv',rows)
    aggregate_all=aggregate(rows,['law','policy']); conf=aggregate(rows,['law','UID','phase','policy'])
    values={x['policy']:x for x in aggregate_all}
    np.testing.assert_allclose(values['B5-R']['marginal_ppm'],p['new_high']['point_ppm'],atol=2e-9,rtol=1e-10)
    v={(q['UID'],q['phase'],q['policy']):q for q in conf}
    wins={k:sum(v[u,p,'B5-R'][k]<v[u,p,'B2-M'][k] for u in range(1,8) for p in range(1,4)) for k in ('pair_ppm','marginal_ppm','conditional_next_miss')}
    write_csv(HERE/'primary_sparse_configurations.csv',conf)
    write_csv(HERE/'primary_sparse_figure_data.csv',aggregate_all)
    # Publish the validated table atomically on Windows too, including on reruns.
    (HERE/'primary_sparse_sessions_partial.csv').replace(HERE/'primary_sparse_sessions.csv')
    out=dict(summary=aggregate_all,B5_lower_config_counts_out_of_21=wins,elapsed_s=time.monotonic()-st)
    (HERE/'primary_sparse_result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2),flush=True)
