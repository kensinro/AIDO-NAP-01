"""Reference workflow for iid discrete binary-target data; no automatic causal or sufficiency claims."""
import numpy as np

def run(x,z,y,train,test,*,iid_confirmed=False,representation_fixed=False,margin=0.01,B=199,seed=1,alpha=.05):
    x,z,y=map(np.asarray,(x,z,y)); train,test=map(np.asarray,(train,test)); n=len(y)
    if not iid_confirmed or not representation_fixed: return {'status':'ABSTAIN_ASSUMPTIONS'}
    if any(v.ndim!=1 or len(v)!=n for v in (x,z,y)) or not np.isin(y,[0,1]).all(): raise ValueError('aligned discrete codes and binary target required')
    if any(v.dtype.kind not in 'biu' for v in (x,z,y,train,test)): raise ValueError('integer codes/indices required')
    if not (0<alpha<1 and np.isfinite(margin) and margin>=0 and isinstance(B,int) and B>=1 and 1/(B+1)<=alpha): raise ValueError('invalid settings')
    if len(train)==0 or len(test)==0 or not np.array_equal(np.sort(np.r_[train,test]),np.arange(n)): raise ValueError('partition required')
    _,x=np.unique(x,return_inverse=True); _,z=np.unique(z,return_inverse=True); k=x.max()+1; l=z.max()+1
    mapping=np.full(k,-1)
    for a,b in zip(x,z):
        if mapping[a]!=-1 and mapping[a]!=b: raise ValueError('Z must be fixed deterministic function of X')
        mapping[a]=b
    groups=[np.flatnonzero(z==i) for i in range(l)]
    def stat(v):
        m=np.bincount(x,minlength=k); s=np.bincount(x,weights=v,minlength=k); g=0.
        for j in range(l):
            a=mapping==j; q=s[a].sum()/m[a].sum()
            if q in (0,1): continue
            for o,e in [(s[a],m[a]*q),(m[a]-s[a],m[a]*(1-q))]:
                b=o>0; g+=2*np.sum(o[b]*np.log(o[b]/e[b]))
        return g
    def predict(v):
        fallback=(v[train].sum()+.5)/(len(train)+1)
        def q(w,K):
            c=np.bincount(w[train],minlength=K); s=np.bincount(w[train],weights=v[train],minlength=K)
            return np.where(c>0,(s+.5)/(c+1),fallback)[w[test]]
        a,b=q(x,k),q(z,l); yy=v[test]; return np.log(np.where(yy==1,a/b,(1-a)/(1-b)))
    obs=stat(y); dif=predict(y); gap=float(dif.mean()); rng=np.random.default_rng(seed); eg=ep=0
    informative=sum(len(i) for i in groups if len(np.unique(x[i]))>1 and len(np.unique(y[i]))>1)
    for _ in range(B):
        v=y.copy()
        for i in groups: v[i]=rng.permutation(y[i])
        eg+=stat(v)>=obs-1e-12; ep+=predict(v).mean()>=gap-1e-12
    pg=(eg+1)/(B+1); pp=(ep+1)/(B+1)
    # Conditional on trained models, iid heldout loss differences: conservative Hoeffding interval.
    # Fixed smoothed probabilities >= .5/(ntrain+1), including fallback.
    bound=np.log(2*(len(train)+1)); radius=2*bound*np.sqrt(np.log(2/alpha)/(2*len(test)))
    lo,hi=gap-radius,gap+radius
    status='LOSS_EVIDENCE' if informative and pg<=alpha else 'LOSS_UNRESOLVED'
    utility='RAW_PREFERRED' if lo>margin else 'EXTRACTED_PREFERRED' if hi< -margin else 'UTILITY_UNRESOLVED'
    return dict(status=status,utility=utility,p_g=pg,p_predictive_secondary=pp,combined_p=min(1.,2*min(pg,pp)),gap=gap,utility_interval=[lo,hi],informative_rows=informative,strata_sizes=[len(i) for i in groups],n=n,train_n=len(train),test_n=len(test),permutations=B,margin=margin,warning='Secondary p-value not an additional unadjusted rejection; no non-rejection proves preservation. Utility conditional on training; preserve raw.')
