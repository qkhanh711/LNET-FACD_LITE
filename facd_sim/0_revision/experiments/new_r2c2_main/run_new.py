from pathlib import Path
import sys,json,hashlib,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
import numpy as np,pandas as pd,yaml
from reviewer_revision.main_euclidean_frontier import instance
from reviewer_single_service_v1.solver import solve,MILP_OPTIONS
from reviewer_revision.run import save_run
out=Path(__file__).resolve().parent
cfg=yaml.safe_load((root/'config.yml').read_text())
def worker(seed):
 warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
 MILP_OPTIONS['threads']=1
 I,w=instance(cfg,seed);rows=[]
 for beta in cfg['solver']['beta_grid']:
  name=f'main_euclidean_{seed}_b{beta:g}';file=out/(name+'_metrics.json')
  if file.exists():m=json.loads(file.read_text())
  else:
   L,z,m,logs=solve(I,beta=float(beta),iterations=30)
   assert m['fractional_pairs']==0 and m['max_store_violation']<1e-7 and m['max_memory_violation']<1e-7
   save_run(out,name,I,L,z,m,logs)
  rows.append(dict(name=name,**m))
  print('DONE',seed,beta,'bytes',m['bytes_norm'],'error',m['error'],flush=True)
 return rows
if __name__=='__main__':
 paths=[root/f for f in ['config.yml','workload.py','reviewer_revision/model.py','reviewer_single_service_v1/solver.py','reviewer_revision/main_euclidean_frontier.py','reviewer_revision/run.py']]
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
 (out/'manifest.json').write_text(json.dumps(dict(config=cfg,source_sha256=hashes,controller='single_service_v1',iterations=30,menu_period=5,beta_units='dimensionless normalized beta; not the legacy raw beta',scope='Main Euclidean workload, 20 seeds, 15 normalized betas, FACD only; legacy baselines retained separately; no routed-link constraints or latency model',threads_per_milp=1),indent=2))
 begin=time.perf_counter();rows=[];errors=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(worker,s):s for s in cfg['experiments']['seeds']}
  for f in as_completed(futures):
   try:rows.extend(f.result())
   except Exception as e:errors.append(dict(seed=futures[f],error=repr(e)));print('FAILED',errors[-1],flush=True)
   pd.DataFrame(rows).to_csv(out/'completed.csv',index=False)
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
 (out/'run_result.json').write_text(json.dumps(dict(completed=len(rows),errors=errors,elapsed_seconds=time.perf_counter()-begin),indent=2))
 print('FINISHED',len(rows),'errors',errors,flush=True)
