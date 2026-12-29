"""Regenerate initial observations from frozen seeds; cross-check against recorded risk/gap using independent NumPy calculation. Not an independent experiment."""
from run import law,cfg,P
from numba import njit
import pandas as pd,numpy as np,json
@njit
def regenerate(w,p,n,base,R):
 xout=np.empty((R,n),np.uint8); yout=np.empty((R,n),np.uint8);cdf=np.cumsum(w)
 for r in range(R):
  np.random.seed(base+r); x=np.searchsorted(cdf,np.random.random(n)); y=(np.random.random(n)<p[x]).astype(np.int64);xout[r]=x;yout[r]=y
 return xout,yout
D=pd.read_csv(P/'replicates.csv'); a={}; maxerr=0.; count=0
for fi,f in enumerate(cfg['families']):
 w,p,_=law(f);k=len(w)
 for ni,n in enumerate(cfg['n']):
  x,y=regenerate(w,p,n,cfg['seed']+100000*fi+10000*ni,cfg['replicates']);a[f'{f}_{n}_X']=x;a[f'{f}_{n}_Y']=y
  g=D[(D.family==f)&(D.n==n)].sort_values('replicate');nt=int(.7*n)
  for r,(xx,yy) in enumerate(zip(x,y)):
   xt=xx[:nt];yt=yy[:nt];xe=xx[nt:];ye=yy[nt:];ct=np.bincount(xt,minlength=k);st=np.bincount(xt,weights=yt,minlength=k);fb=(yt.sum()+.5)/(nt+1)
   qx=np.where(ct>0,(st+.5)/(ct+1),fb);zt=xt%2;cz=np.bincount(zt,minlength=2);sz=np.bincount(zt,weights=yt,minlength=2);qz=np.where(cz>0,(sz+.5)/(cz+1),fb)
   rx=-np.sum(w*(p*np.log(qx)+(1-p)*np.log1p(-qx)));q=qz[np.arange(k)%2];rz=-np.sum(w*(p*np.log(q)+(1-p)*np.log1p(-q)));obs=np.mean(ye*np.log(qx[xe]/qz[xe%2])+(1-ye)*np.log((1-qx[xe])/(1-qz[xe%2])))
   err=max(abs(rx-g.iloc[r].risk_raw),abs(rz-g.iloc[r].risk_extracted),abs(obs-g.iloc[r].observed_gap),abs((xx%2).sum()-g.iloc[r].n_z1));maxerr=max(maxerr,err);count+=1
assert maxerr<1e-10
np.savez_compressed(P/'observations.npz',**a);(P/'verification.json').write_text(json.dumps({'observations_regenerated_from_frozen_seeds':count,'max_abs_error_independent_numpy_risk_gap_and_stratum_count':maxerr,'scope':'cross-check all original dataset observations, not independent replication or independent re-computation of permutation p-values'},indent=2));print(count,maxerr)
