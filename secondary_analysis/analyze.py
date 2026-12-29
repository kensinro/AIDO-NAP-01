"""Secondary exploratory analyses of archived datasets; no new permutations or observations."""
import io,zipfile,sys
from pathlib import Path
import numpy as np,pandas as pd
P=Path(sys.argv[1]); O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(P) as z:
 d=pd.read_csv(z.open('replicates.csv')); gaps=pd.read_csv(z.open('gaps.csv')); s=pd.read_csv(z.open('summary.csv'))
 obs=np.load(io.BytesIO(z.read('observations.npz')))
 # Use archived generating law exactly; isolated pure function, no archived driver execution.
 src=z.read('run.py').decode(); text=src[src.index('def law(f):'):src.index('@njit')]
 ns={'np':np};exec(text,ns);law=ns['law']
 rows=[]
 for (f,n),a in d.groupby(['family','n'],sort=False):
  w,p,_=law(f);k=len(w); nt=int(.7*n); X=obs[f'{f}_{n}_X'];Y=obs[f'{f}_{n}_Y']
  for r,(x,y) in enumerate(zip(X,Y)):
   ct=np.bincount(x[:nt],minlength=k);st=np.bincount(x[:nt],weights=y[:nt],minlength=k)
   ce=np.bincount(x[nt:],minlength=k);se=np.bincount(x[nt:],weights=y[nt:],minlength=k)
   zct=np.array([ct[j::2].sum() for j in range(2)]);zst=np.array([st[j::2].sum() for j in range(2)])
   for b in [.1,.5,1.,2.]:
    fallback=(st.sum()+b)/(ct.sum()+2*b)
    q=np.where(ct>0,(st+b)/(ct+2*b),fallback)
    qz=np.where(zct>0,(zst+b)/(zct+2*b),fallback)[np.arange(k)%2]
    rx=-np.sum(w*(p*np.log(q)+(1-p)*np.log1p(-q)))
    rz=-np.sum(w*(p*np.log(qz)+(1-p)*np.log1p(-qz)))
    g=np.sum(se*np.log(q/qz)+(ce-se)*np.log((1-q)/(1-qz)))/ce.sum()
    rows.append([f,n,r,b,rz-rx,g,rx,rz])
 v=pd.DataFrame(rows,columns=['family','n','replicate','pseudocount','expected_gap','observed_gap','risk_raw','risk_extracted'])
 base=v[v.pseudocount==.5].merge(d,on=['family','n','replicate'],suffixes=('_new','_archived'),validate='one_to_one')
 err=max(np.max(np.abs(base[m+'_new']-base[m+'_archived'])) for m in ['expected_gap','observed_gap','risk_raw','risk_extracted'])
 assert len(base)==4200 and err<1e-12,err
 v.to_csv(O/'smoothing_replicates.csv',index=False)
 sm=v.groupby(['family','n','pseudocount'],sort=False).agg(expected_mean=('expected_gap','mean'),expected_mcse=('expected_gap',lambda x:x.std()/np.sqrt(len(x))),observed_mean=('observed_gap','mean'),observed_mcse=('observed_gap',lambda x:x.std()/np.sqrt(len(x)))).reset_index()
 sm.to_csv(O/'smoothing_summary.csv',index=False)
 g=gaps[gaps.measure.isin(['expected_gap','observed_gap'])];g.to_csv(O/'archived_gap_intervals.csv',index=False)
 rows=[]
 for (f,n),a in list(d.groupby(['family','n'],sort=False))+[(('ALT',0),d[d.family.isin(['F1','F2','F3','F4'])]),(('NULL',0),d[~d.family.isin(['F1','F2','F3','F4'])])]:
  A=a.G_full<=.05; B=a.G_full<=.025; D=a.Predictive<=.025; E=a.Bonferroni<=.05
  assert (E==(B|D)).all()
  rows.append([f,n,len(a),A.sum(),B.sum(),D.sum(),E.sum(),(A&~B).sum(),(D&~B).sum(),(D&~B&A).sum(),(D&~A).sum(),(A&~E).sum()])
 pd.DataFrame(rows,columns=['family','n','N','G_05','G_025','D_025','combination','threshold_cost','complementarity_gain','restored','novel','lost_vs_G_05']).to_csv(O/'threshold_decomposition.csv',index=False)
 a=d[d.family.isin(['F1','F2','F3','F4'])].copy()
 for m in ['G_full','Pearson_full','Bonferroni']:a[m]=(a[m]<=.05).astype(float)
 a['paired_delta']=a.Bonferroni-a.G_full
 rows=[]
 for m in ['G_full','Pearson_full','Bonferroni','paired_delta']:
  ss=a.groupby(['family','n'])[m].agg(['mean','var','size']);mu=ss['mean'].mean();se=np.sqrt((ss['var']/ss['size']).sum())/len(ss)
  rows.append([m,mu,se,mu-1.96*se,mu+1.96*se])
 pd.DataFrame(rows,columns=['measure','mean','mcse','lo','hi']).to_csv(O/'aggregate_uncertainty.csv',index=False)
 print('Baseline max absolute error:',err)
 print(sm[sm.family.isin(['F1','F2','F3','F4'])].pivot(index=['family','n'],columns='pseudocount',values='expected_mean').to_string())
