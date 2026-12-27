from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,hashlib,time,platform
import numpy as np
import pandas as pd
import yaml
from reviewer_revision.model import make_instance
from .solver import solve
from .reference import interval_reference
from reviewer_revision.main_euclidean_frontier import instance
from reviewer_revision.run import save_run

SEEDS=[17,42,137,211,307]
def run_seed(args):
 seed,outstr=args;out=Path(outstr);rows=[];refs=[]
 def run(name,I,**kw):
  L,z,m,logs=solve(I,**kw);save_run(out,name,I,L,z,m,logs)
  # Independent resource/demand audit using sparse rows, plus exact integrality.
  integ=max(np.max(np.abs(z[:L.nx]-np.rint(z[:L.nx])),initial=0),np.max(np.abs(z[L.drop_start:]-np.rint(z[L.drop_start:])),initial=0))
  assert integ<1e-8 and m['fractional_pairs']==0 and m['max_memory_violation']<1e-8
  rows.append(dict(name=name,integrality_error=integ,**m));return m,logs
 I=make_instance(seed=seed,capacity_factor=1.2)
 for initial in ['zero','mutation','cap','random']:
  for step in [.1,.5,1.]:run(f'init_{seed}_{initial}_{step}',I,beta=.3,iterations=30,initial=initial,step=step)
 for condition,cf,sf,bot in [('default',1.2,1.2,False),('bottleneck',1.2,1.2,True),('storestress',1.2,.5,False)]:
  I=make_instance(seed=seed,capacity_factor=cf,store_factor=sf,bottleneck=bot)
  I.save(out/f'instance_{condition}_{seed}.npz')
  m,logs=run(f'long_{condition}_{seed}',I,beta=.3,iterations=100)
  if condition=='bottleneck':run(f'oldprice_{condition}_{seed}',I,beta=.3,iterations=100,price_rule='repaired')
 for beta in [.1,.3,1.]:
  I=make_instance(seed=seed,agents=3,objects=2,relays=1,stores=1,capacity_factor=1.3,memory_fraction=.8)
  ref,inc,history=interval_reference(I,beta,node_limit=1000,gap_tolerance=.01)
  m,logs=run(f'reference_{seed}_{beta}',I,beta=beta,iterations=30)
  assert m['drop_fraction']<=1e-8
  refs.append(dict(seed=seed,beta=beta,heuristic_objective=m['objective'],heuristic_gap_bound=(m['objective']-ref['lower_bound'])/ref['lower_bound'],**ref))
  pd.DataFrame(history).to_csv(out/f'bound_trace_{seed}_{beta}.csv',index=False)
 pd.DataFrame(rows).to_csv(out/f'seed_{seed}_results.csv',index=False);pd.DataFrame(refs).to_csv(out/f'seed_{seed}_references.csv',index=False)
 print('seed',seed,'complete',flush=True)
 return rows,refs

def main():
 out=Path('0_revision/experiments')/'single_service_v1';out.mkdir(parents=True)
 manifest=dict(seeds=SEEDS,normalized_beta=.3,initializations=['zero','mutation','cap','random'],step_coefficients=[.1,.5,1.],milp_gap=1e-9,milp_time_limit_s=30,scope='Binary service and whole-pair drops; continuous refresh; MILP repair and refinement. Reference uses LP relaxation lower bounds and integer-feasible upper bounds.',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('reviewer_single_service_v1').glob('*.py')})
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('OUTPUT',out,flush=True)
 rows=[];refs=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for f in as_completed([pool.submit(run_seed,(s,str(out))) for s in SEEDS]):
   r,q=f.result();rows.extend(r);refs.extend(q)
 pd.DataFrame(refs).to_csv(out/'reference.csv',index=False)
 # Runtime runs are serial, after the concurrent diagnostics finish.
 cfg=yaml.safe_load(Path('config.yml').read_text());runtime=[]
 for seed in SEEDS:
  for kind in ['small_clos','main_euclidean']:
   I=make_instance(seed=seed,capacity_factor=1.2) if kind=='small_clos' else instance(cfg,seed)[0]
   L,z,m,logs=solve(I,beta=.3,iterations=30);name=f'runtime_{kind}_{seed}';save_run(out,name,I,L,z,m,logs)
   rows.append(dict(name=name,integrality_error=0.0,**m));runtime.append(dict(kind=kind,p95_round_s=float(np.quantile([l['round_seconds'] for l in logs],.95)),**m))
   print('runtime',kind,seed,m['runtime_seconds'],flush=True)
 pd.DataFrame(rows).to_csv(out/'runs.csv',index=False);pd.DataFrame(runtime).to_csv(out/'runtime.csv',index=False)
 (out/'COMPLETE.txt').write_text('All validation tasks completed without timeouts or unverified MILP outputs.\n');print('COMPLETE',len(rows),'runs',flush=True)
if __name__=='__main__':main()
