import pandas as pd,numpy as np,json
from scipy.stats import binomtest
from pathlib import Path
P=Path(__file__).parent; d=pd.read_csv(P/'replicates.csv');cfg=json.loads((P/'protocol.json').read_text());M=cfg['primary_methods'];rng=np.random.default_rng(77501);s=[];c=[];gaps=[]
for (f,n),a in d.groupby(['family','n'],sort=False):
 N=len(a);b=(a[M]<=.05).astype(int);z=1.959963984540054
 for m in M:
  p=b[m].mean();den=1+z*z/N;cen=(p+z*z/(2*N))/den;half=z*np.sqrt(p*(1-p)/N+z*z/(4*N*N))/den
  s.append([f,n,m,N,int(b[m].sum()),p,max(0,cen-half),min(1,cen+half)])
 for m in M[1:]:
  v=(b[m]-b.G_full).values;up=(v==1).sum();dn=(v==-1).sum();boot=v[rng.integers(0,N,(2000,N))].mean(axis=1);p=binomtest(up,up+dn,.5,alternative='greater').pvalue if up+dn else 1.
  c.append([f,n,m,int(up),int(dn),v.mean(),*np.quantile(boot,[.025,.975]),p])
 for m in ['loss','expected_gap','observed_gap','error_difference','risk_raw','risk_extracted','n_z1']:
  v=a[m].values;boot=v[rng.integers(0,N,(2000,N))].mean(axis=1);gaps.append([f,n,m,v.mean(),*np.quantile(boot,[.025,.975])])
s=pd.DataFrame(s,columns=['family','n','method','replicates','rejects','rate','wilson_lo','wilson_hi']);c=pd.DataFrame(c,columns=['family','n','method','unique_gain','unique_loss','delta','paired_lo','paired_hi','p_one_sided']);c['holm_primary']=np.nan;idx=c.index[(c.method=='Bonferroni')&c.family.isin(['F1','F2','F3','F4'])];order=c.loc[idx,'p_one_sided'].sort_values().index;adj=np.maximum.accumulate(c.loc[order,'p_one_sided'].to_numpy()*np.arange(len(order),0,-1));c.loc[order,'holm_primary']=np.minimum(adj,1.)
s.to_csv(P/'summary.csv',index=False);c.to_csv(P/'contrasts.csv',index=False);pd.DataFrame(gaps,columns=['family','n','measure','mean','bootstrap_lo','bootstrap_hi']).to_csv(P/'gaps.csv',index=False)
print('Primary contrasts:\n',c.loc[idx].to_string(index=False));print('Null range and mean:',s[~s.family.isin(['F1','F2','F3','F4'])].groupby('method').rate.agg(['min','max','mean']));print('Alt average:',s[s.family.isin(['F1','F2','F3','F4'])].groupby('method').rate.mean());print('F1/F2/F4 intervals',pd.DataFrame(gaps,columns=['family','n','measure','mean','lo','hi']).query('family in ["F1","F2","F4"] and n==80 and measure in ["expected_gap","observed_gap","error_difference"]').to_string(index=False))
assert len(d)==4200 and len(s)==105 and len(idx)==12 and d[M].notna().all().all();assert ((d[M]>=.005)&(d[M]<=1)).all().all();assert np.allclose(d.Bonferroni,np.minimum(1,2*np.minimum(d.G_full,d.Predictive)));assert np.allclose(d.expected_gap,d.risk_extracted-d.risk_raw);assert np.allclose(d.error_difference,d.expected_gap-d.loss)
