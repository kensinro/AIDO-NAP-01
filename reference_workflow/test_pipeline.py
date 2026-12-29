import numpy as np,json
from pipeline import run
rng=np.random.default_rng(611); n=800;x=rng.integers(0,8,n);z=x%2;y=((x//2%2)^(x//4%2)); tr=np.arange(560);te=np.arange(560,n); kw=dict(iid_confirmed=True,representation_fixed=True,seed=72)
r=run(x,z,y,tr,te,**kw); assert r['status']=='LOSS_EVIDENCE'; assert r==run(x,z,y,tr,te,**kw)
s=run(x,x,y,tr,te,**kw);assert s['status']=='LOSS_UNRESOLVED' and s['informative_rows']==0 and s['p_g']==1 and abs(s['gap'])<1e-12
assert run(x,z,y,tr,te)['status']=='ABSTAIN_ASSUMPTIONS'
for a,b in [(tr, tr),(tr,te[:-1])]:
 try: run(x,z,y,a,b,**kw)
 except ValueError: pass
 else: raise AssertionError('invalid split')
try: run(x,rng.integers(0,2,n),y,tr,te,**kw)
except ValueError: pass
else: raise AssertionError('invalid map')
# permutation-invariant integer relabeling, same group order for affine transform
assert r==run(3*x+9,2*z+1,y,tr,te,**kw)
print(json.dumps({'checks':7,'loss_fixture':r,'reversible_fixture':s},indent=2))
