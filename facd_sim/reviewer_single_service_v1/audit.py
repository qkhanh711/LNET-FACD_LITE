from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from reviewer_revision.model import make_instance,path_cost
from reviewer_revision.main_euclidean_frontier import instance

def audit(out):
 cfg=yaml.safe_load(Path('config.yml').read_text());rows=[];cache={}
 for file in sorted(out.glob('*_metrics.json')):
  name=file.name[:-len('_metrics.json')];m=json.loads(file.read_text());seed=m['seed'];kind='default'
  if name.startswith('reference_'):kind='reference'
  elif 'main_euclidean' in name:kind='main_euclidean'
  elif 'bottleneck' in name:kind='bottleneck'
  elif 'storestress' in name:kind='storestress'
  key=(kind,seed)
  if key not in cache:
   if kind=='main_euclidean':I=instance(cfg,seed)[0]
   elif kind=='reference':I=make_instance(seed=seed,agents=3,objects=2,relays=1,stores=1,capacity_factor=1.3,memory_fraction=.8)
   else:I=make_instance(seed=seed,capacity_factor=1.2,store_factor=.5 if kind=='storestress' else 1.2,bottleneck=kind=='bottleneck')
   cache[key]=I
  I=cache[key];sol=np.load(out/(name+'_solution.npz'));u=sol['refresh'];menu=sol['menu'];df=pd.read_csv(out/(name+'_assignment.csv'))
  load=np.zeros(len(I.edges));store=u.sum(axis=0);served=np.zeros(I.pairs);nservices=np.zeros(I.pairs,int);byte=0.;risk=0.
  for row in df.itertuples(index=False):
   i=int(row.pair);r=int(row.relay);o=I.pair_o[i];rate=float(row.rate)
   served[i]+=rate;nservices[i]+=rate>1e-8
   path=I.fresh_paths[i] if r<0 else I.relay_paths[r][i]
   byte+=rate*I.sizes[o]*path_cost(path)
   for e in path:load[e]+=rate*I.sizes[o]
   if r<0:store[o]+=rate
   else:
    g=I.gamma[i];risk+=I.psi[i]*rate*(g/(u[r,o]+g) if g>0 else 0.)
  for r,o in np.argwhere(menu):
   path=I.refresh_paths[r][o];flow=u[r,o]*I.sizes[o];byte+=flow*path_cost(path)
   for e in path:load[e]+=flow
  binary_drop=np.max(np.abs(sol['dropped_rates']/I.q-np.rint(sol['dropped_rates']/I.q)),initial=0)
  row=dict(name=name,byte_error=abs(byte/I.B0-m['bytes_norm']),risk_error=abs(risk/I.D-m['error']),split_pairs=int(np.sum(nservices>1)),drop_integrality=binary_drop,demand_error=float(np.max(np.abs(served+sol['dropped_rates']-I.q))),link_violation=float(np.max(load/I.capacity-1,initial=0)),store_violation=float(np.max(store/np.maximum(I.store,1e-12)-1,initial=0)),memory_violation=float(np.max((menu*I.sizes).sum(axis=1)/I.memory-1,initial=0)))
  assert row['split_pairs']==0 and max(row[k] for k in ['byte_error','risk_error','drop_integrality','demand_error','link_violation','store_violation','memory_violation'])<1e-6,row
  rows.append(row)
 d=pd.DataFrame(rows);d.to_csv(out/'independent_audit.csv',index=False)
 summary={k:float(d[k].max()) for k in d.columns if k!='name'};summary.update(runs=len(d),passed=True)
 (out/'audit_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 audit(Path('0_revision/experiments/single_service_v1'))
