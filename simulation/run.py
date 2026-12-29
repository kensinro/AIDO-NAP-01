import numpy as np,pandas as pd,json,time,platform
from numba import njit,prange,set_num_threads
from pathlib import Path
P=Path(__file__).parent; cfg=json.loads((P/'protocol.json').read_text());set_num_threads(4)
def law(f):
 k=16 if f.startswith('F4') else 8;x=np.arange(k);z=x%2;a=x//2%2;b=x//4%2;c=x//8%2
 ps=[.35,.30,.65,.40] if k==16 else ([.05,.5,.5] if f.startswith('F2') else [.5,.5,.5]);w=np.ones(k)
 for j,p in enumerate(ps):w*=np.where((x>>j)&1,p,1-p)
 h=np.zeros(k);s=(2*a-1)*(2*b-1)
 if f=='F1':h=.05*s
 if f=='F2':h=.25*s*z
 if f=='F3':h=s*np.where(z==0,.20,-.10)
 if f=='F4':h=.15*s*(2*c-1)
 y=.5+.15*(2*z-1)+h;parity=a^b^(c if k==16 else 0)
 return w,y,[x,z,z+2*parity,z+2*parity+4*b+(8*c if k==16 else 0)]
@njit
def stats(ct,sy,k):
 g=0.;chi=0.
 for z in range(2):
  n=0;s=0
  for x in range(z,k,2):n+=ct[x];s+=sy[x]
  if n==0 or s==0 or s==n:continue
  for x in range(z,k,2):
   m=ct[x];a=sy[x]
   if m==0:continue
   e=m*s/n;e0=m-e
   if a>0:g+=2*a*np.log(a/e)
   if m-a>0:g+=2*(m-a)*np.log((m-a)/e0)
   chi+=(a-e)**2/e+(m-a-e0)**2/e0
 return g,chi
@njit
def pred(ct,st,ce,se,k,w,p,truth):
 fallback=(st.sum()+.5)/(ct.sum()+1.);qz=np.empty(2)
 for z in range(2):
  n=0;s=0
  for x in range(z,k,2):n+=ct[x];s+=st[x]
  qz[z]=(s+.5)/(n+1.) if n else fallback
 gap=0.;rx=0.;rz=0.
 for x in range(k):
  q=(st[x]+.5)/(ct[x]+1.) if ct[x] else fallback;q1=qz[x%2];a=se[x];m=ce[x]
  gap+=a*np.log(q/q1)+(m-a)*np.log((1-q)/(1-q1))
  if truth:
   rx-=w[x]*(p[x]*np.log(q)+(1-p[x])*np.log(1-q));rz-=w[x]*(p[x]*np.log(q1)+(1-p[x])*np.log(1-q1))
 return gap/ce.sum(),rz-rx,rx,rz
@njit(parallel=True)
def run(w,p,n,R,B,base):
 k=len(w);out=np.zeros((R,10));cdf=np.cumsum(w)
 for r in prange(R):
  np.random.seed(base+r);x=np.searchsorted(cdf,np.random.random(n));y=(np.random.random(n)<p[x]).astype(np.int64)
  nt=int(.7*n);ct=np.zeros(k,np.int64);ce=np.zeros(k,np.int64);idx0=np.where(x%2==0)[0];idx1=np.where(x%2==1)[0]
  for i in range(n):
   if i<nt:ct[x[i]]+=1
   else:ce[x[i]]+=1
  st=np.zeros(k,np.int64);se=np.zeros(k,np.int64);yp=y.copy();obs=np.zeros(4);exceed=np.zeros(4,np.int64)
  for b in range(B+1):
   if b:
    for idx in (idx0,idx1):
     for j in range(len(idx)-1,0,-1):
      t=np.random.randint(j+1);i1=idx[j];i2=idx[t];v=yp[i1];yp[i1]=yp[i2];yp[i2]=v
   st[:]=0;se[:]=0
   for i in range(n):
    if i<nt:st[x[i]]+=yp[i]
    else:se[x[i]]+=yp[i]
   g,c=stats(ct+ce,st+se,k);gt,_=stats(ce,se,k);gap,eg,rx,rz=pred(ct,st,ce,se,k,w,p,b==0);vals=np.array([g,c,gt,gap])
   if b==0:obs=vals;out[r,5:9]=np.array([gap,eg,rx,rz]);out[r,9]=len(idx1)
   else:
    for j in range(4):
     if vals[j]>=obs[j]-1e-12:exceed[j]+=1
  pv=(1+exceed)/(B+1);out[r,:4]=pv;out[r,4]=min(1.,2*min(pv[0],pv[3]))
 return out
def mi(w,y,m):
 py=np.dot(w,y);ret=0.
 for z in np.unique(m):
  a=m==z;mass=w[a].sum();q=np.dot(w[a],y[a])/mass
  ret+=mass*(q*np.log(q/py)+(1-q)*np.log((1-q)/(1-py)))
 return ret
if __name__=='__main__':
 start=time.time();rows=[];truth=[]
 for fi,f in enumerate(cfg['families']):
  w,p,m=law(f);mis=[mi(w,p,t) for t in m];truth.append(dict(family=f,MI_raw=mis[0],MI_extracted=mis[1],MI_joint=mis[2],MI_reversible=mis[3],loss=mis[0]-mis[1]))
  for ni,n in enumerate(cfg['n']):
   t=time.time();a=run(w,p,n,cfg['replicates'],cfg['permutations'],cfg['seed']+100000*fi+10000*ni)
   d=pd.DataFrame(a,columns=cfg['primary_methods']+['observed_gap','expected_gap','risk_raw','risk_extracted','n_z1']);d.insert(0,'replicate',np.arange(len(d)));d.insert(0,'n',n);d.insert(0,'family',f);d['loss']=mis[0]-mis[1];d['error_difference']=d.expected_gap-d.loss;rows.append(d);print(f,n,round(time.time()-t,2),flush=True)
 pd.concat(rows).to_csv(P/'replicates.csv',index=False);pd.DataFrame(truth).to_csv(P/'truth.csv',index=False);(P/'runtime.json').write_text(json.dumps({'wall_seconds':time.time()-start,'python':platform.python_version(),'numpy':np.__version__,'threads':4,'platform':platform.platform()},indent=2))
