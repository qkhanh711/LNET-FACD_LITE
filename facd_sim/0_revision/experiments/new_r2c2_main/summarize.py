from pathlib import Path
import sys,json
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from reviewer_single_service_v1.audit import audit
p=Path(__file__).resolve().parent
files=sorted(p.glob('main_euclidean_*_metrics.json'))
d=pd.DataFrame([dict(name=f.name.removesuffix('_metrics.json'),**json.loads(f.read_text())) for f in files])
assert len(d)==300 and d.groupby('beta').seed.nunique().eq(20).all()
from reviewer_revision.main_euclidean_frontier import instance
import yaml
cfg=yaml.safe_load((root/'config.yml').read_text());instances={}
store_norm=[]
for row in d.itertuples():
 if row.seed not in instances:instances[row.seed]=instance(cfg,row.seed)[0]
 I=instances[row.seed];stores=pd.read_csv(p/(row.name+'_stores.csv'))
 store_norm.append(float(np.dot(stores.load_requests_s,I.sizes)/np.sum(I.q*I.sizes[I.pair_o])))
d['store_norm']=store_norm
d.to_csv(p/'all_runs.csv',index=False)
audit(p)
rows=[]
for beta,g in d.groupby('beta'):
 row={'beta_norm':beta,'n':len(g),'eligible':bool((g.drop_fraction<1e-8).all() and (g.max_store_violation<1e-7).all() and (g.max_memory_violation<1e-7).all())}
 for col in ['bytes_norm','error','drop_fraction','store_norm']:
  if col not in g:continue
  row[col+'_mean']=g[col].mean();row[col+'_ci95']=1.96*g[col].std(ddof=1)/np.sqrt(len(g))
 rows.append(row)
a=pd.DataFrame(rows);a.to_csv(p/'aggregate.csv',index=False)
v=a[(a.eligible)&(a.error_mean<=.05)]
assert len(v)>0
target=v.sort_values('bytes_norm_mean').iloc[0].to_dict()
old=pd.read_csv(root/'0_revision/experiments/legacy_r2c2_probe/comparison.csv');old=old[old.method=='facd_lite'].iloc[0].to_dict()
# Paired costs, each controller at its respective aggregate-selected grid point.
g=d[d.beta==target['beta_norm']].set_index('seed')
legacy=pd.read_csv(root/'0_revision/experiments/legacy_r2c2_probe/raw/figure2_frontier_raw.csv')
l=legacy[(legacy.method=='facd_lite')&(legacy.knob==old['knob'])].set_index('seed')
paired=g[['bytes_norm','error']].join(l[['bytes_norm','error']],lsuffix='_new',rsuffix='_old')
for col in ['bytes_norm','error']:paired[col+'_difference']=paired[col+'_new']-paired[col+'_old']
paired.to_csv(p/'paired_selected.csv')
summary={'new':target,'old':old,'new_vs_old_bytes_relative_percent':100*(target['bytes_norm_mean']/old['bytes_norm_mean']-1),'new_traffic_cost_reduction_percent':100*(1-target['bytes_norm_mean']),'max_drop_fraction':float(d.drop_fraction.max()),'max_store_violation':float(d.max_store_violation.max()),'max_memory_violation':float(d.max_memory_violation.max()),'max_split_pairs':int(d.fractional_pairs.max()),'latency_measured':False,'scope':'Two full-controller versions at separately selected grid points; not an isolated repair ablation. New beta normalized; legacy beta raw. Both use original Euclidean workload, not routed capacity.'}
(p/'summary.json').write_text(json.dumps(summary,indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6,4))
for data,label,color in [(pd.read_csv(root/'0_revision/experiments/legacy_r2c2_probe/tables/figure2_frontier_aggregate.csv').query("method == 'facd_lite'"),'Original controller','#d95f02'),(a[a.eligible],'Corrected single-service controller','#1b70a6')]:
 data=data.sort_values('bytes_norm_mean');keep=[];best=float('inf')
 for i,row in data.iterrows():
  if row.error_mean<best-1e-12:keep.append(i);best=row.error_mean
 f=data.loc[keep];ax.plot(f.bytes_norm_mean,f.error_mean,'o-',label=label,color=color,markersize=3)
ax.axhline(.05,color='gray',linestyle=':',label='Target modeled risk = 0.05')
ax.set(xlabel='Normalized geometric traffic cost',ylabel='Modeled workflow error');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(p/'old_vs_new.pdf');fig.savefig(p/'old_vs_new.png',dpi=180)
print(json.dumps(summary,indent=2))
