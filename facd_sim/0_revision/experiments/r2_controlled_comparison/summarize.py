from pathlib import Path
import sys,json
import pandas as pd,numpy as np
from scipy.stats import t
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from reviewer_single_service_v1.audit import audit
p=Path(__file__).resolve().parent;d=pd.read_csv(p/'runs.csv')
assert len(d)==80 and d.groupby('method').seed.nunique().eq(20).all()
audit(p)
rows=[]
for method,g in d.groupby('method'):
 row=dict(method=method,n=len(g),risk_pass=int((g.error<=.05).sum()),feasible_no_drop=int(((g.drop_fraction<1e-8)&(g.max_store_violation<1e-8)&(g.max_memory_violation<1e-8)&(g.fractional_pairs==0)).sum()))
 for c in ['bytes_norm','error','store_norm']:
  row[c+'_mean']=float(g[c].mean());row[c+'_ci95']=float(t.ppf(.975,19)*g[c].std(ddof=1)/np.sqrt(20))
 rows.append(row)
a=pd.DataFrame(rows);a.to_csv(p/'comparison.csv',index=False)
f=d[d.method=='facd'].set_index('seed');pairs=[]
for method in ['popularity','nodag','norelay']:
 g=d[d.method==method].set_index('seed').loc[f.index]
 for c in ['bytes_norm','error']:
  delta=g[c]-f[c];pairs.append(dict(method=method,metric=c,mean_difference=float(delta.mean()),ci95=float(t.ppf(.975,19)*delta.std(ddof=1)/np.sqrt(20))))
pd.DataFrame(pairs).to_csv(p/'paired_differences.csv',index=False)
print(a.to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False))
