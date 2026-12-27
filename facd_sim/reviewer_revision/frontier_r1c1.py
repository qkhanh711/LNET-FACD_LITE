"""Matched byte-error frontiers for old/new price residual rules."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import make_instance
from .solver import solve
from .run import save_run
out=Path('0_revision/experiments')/'r1c1_frontier'
out.mkdir(parents=True)
betas=yaml.safe_load(Path('config.yml').read_text())['solver']['beta_grid'];seeds=[17,42,137,211,307];rows=[]
for condition in ['default','bottleneck']:
 for seed in seeds:
  I=make_instance(seed=seed,capacity_factor=1.2,store_factor=1.2,bottleneck=condition=='bottleneck')
  I.save(out/f'instance_{condition}_{seed}.npz')
  for beta in betas:
   for rule in ['repaired','trial']:
    L,z,m,logs=solve(I,beta=beta,iterations=30,price_rule=rule)
    name=f'{condition}_{seed}_{rule}_b{beta:g}'
    save_run(out,name,I,L,z,m,logs)
    rows.append(dict(condition=condition,rule=rule,**m))
  pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
  print(condition,seed,'complete',flush=True)
df=pd.DataFrame(rows)
df['eligible']=(df.drop_fraction<=1e-7)&(df.max_capacity_violation<=1e-7)&(df.max_store_violation<=1e-7)
agg=[];front=[];targets=[]
for (condition,rule,beta),g in df.groupby(['condition','rule','beta']):
 if g.eligible.all() and len(g)==len(seeds):
  row=dict(condition=condition,rule=rule,beta=beta,bytes_norm=g.bytes_norm.mean(),error=g.error.mean(),bytes_ci=2.776445*g.bytes_norm.std()/np.sqrt(5),error_ci=2.776445*g.error.std()/np.sqrt(5))
  agg.append(row)
a=pd.DataFrame(agg);a.to_csv(out/'aggregate_eligible.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,condition in zip(axs,['default','bottleneck']):
 for rule,c,label in [('repaired','#d95f02','FACD: post-repair residual (old)'),('trial','#1b70a6','FACD: pre-repair residual (fixed)')]:
  g=a[(a.condition==condition)&(a.rule==rule)].copy()
  mask=[]
  for _,r in g.iterrows():
   mask.append(not (((g.bytes_norm<=r.bytes_norm)&(g.error<=r.error))&((g.bytes_norm<r.bytes_norm)|(g.error<r.error))).any())
  f=g.loc[mask].sort_values('bytes_norm').drop_duplicates(['bytes_norm','error']);front.append(f)
  ax.scatter(g.bytes_norm,g.error,color=c,s=9,alpha=.3)
  ax.plot(f.bytes_norm,f.error,'o-',color=c,label=label,markersize=4)
  valid=g[g.error<=.05]
  if len(valid):targets.append(valid.sort_values('bytes_norm').iloc[0].to_dict())
 ax.axhline(.05,color='gray',ls=':',lw=.8)
 ax.set(title=condition.capitalize(),xlabel='Normalized byte-hop traffic');ax.grid(alpha=.2)
axs[0].set_ylabel('Workflow error surrogate');axs[0].legend(fontsize=7)
fig.suptitle('FACD byte–error frontier: paired price-update comparison\n24 agents, 40 objects, 3 relays; 5 seeds; 30 iterations; mean metrics',fontsize=10)
fig.tight_layout();fig.savefig(out/'fig2b_repair_comparison.png',dpi=200);fig.savefig(out/'fig2b_repair_comparison.pdf')
pd.concat(front).to_csv(out/'frontier.csv',index=False);pd.DataFrame(targets).to_csv(out/'target_error_005.csv',index=False)
manifest=dict(seeds=seeds,beta_grid=betas,iterations=30,agents=24,objects=40,relays=3,stores=4,memory_fraction=.25,capacity_factor=1.2,store_factor=1.2,conditions=['default','bottleneck'],eligibility='All five seeds must have drop fraction <=1e-7 and normalized capacity violations <=1e-7 for a beta to enter the averaged frontier.',frontier='Nondominated mean points within each rule and condition; faint dots include other eligible mean points.',scope='Paired diagnostic on revised routed-Clos model; not a reproduction of original 200-agent Figure 2b. Only residual rule changes between paired policies.',source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('reviewer_revision/model.py'),Path('reviewer_revision/solver.py'),Path(__file__)]})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('OUTPUT',out);print('eligible',int(df.eligible.sum()),'/',len(df));print(pd.DataFrame(targets).to_string(index=False))
