from pathlib import Path
import sys,json,time,hashlib,warnings
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
import numpy as np,pandas as pd,yaml
from reviewer_revision.main_euclidean_frontier import instance
from reviewer_revision.model import Layout
from reviewer_single_service_v1.solver import solve,MILP_OPTIONS
from reviewer_revision.run import save_run
out=Path(__file__).resolve().parent;cfg=yaml.safe_load((root/'config.yml').read_text());BETA=3.16227766
METHODS=['facd','popularity','nodag','norelay']
def worker(seed):
 warnings.filterwarnings('ignore',message='Unrecognized options detected.*');MILP_OPTIONS['threads']=1
 I,w=instance(cfg,seed);rows=[]
 for method in METHODS:
  J=replace(I,psi=np.ones(I.pairs),D=float(I.q.sum())) if method=='nodag' else I
  kind={'facd':'facd','popularity':'popularity','nodag':'facd','norelay':'none'}[method]
  L,z,m,logs=solve(J,beta=BETA,iterations=30,menu_kind=kind)
  algo=m['objective'];common=Layout(I,L.menu)
  assert common.n==L.n and np.array_equal(common.pair,L.pair) and np.array_equal(common.relay,L.relay)
  m.update(common.metrics(z,BETA));m.update(method=method,optimization_objective=algo,beta_raw=BETA*I.D/I.B0)
  name=f'main_euclidean_{seed}_{method}';save_run(out,name,I,common,z,m,logs)
  stores=pd.read_csv(out/(name+'_stores.csv'))
  m['store_norm']=float(np.dot(stores.load_requests_s,I.sizes)/np.sum(I.q*I.sizes[I.pair_o]))
  rows.append(dict(name=name,**m));print('DONE',seed,method,m['bytes_norm'],m['error'],flush=True)
 return rows
if __name__=='__main__':
 files=[root/f for f in ['config.yml','workload.py','reviewer_single_service_v1/solver.py','reviewer_revision/model.py']];hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 (out/'manifest.json').write_text(json.dumps(dict(config=cfg,beta_norm=BETA,iterations=30,methods=METHODS,source_sha256=hashes,nodag='All optimization stages use psi=1 and D=sum q via a separate instance. Final allocations rescored with original workflow weights; internal logs retain unweighted optimization metrics.',protocol='Fixed coefficient controlled comparison, not independently tuned frontiers. Coefficient chosen from prior FACD sweep on these same seeds; descriptive in-sample results.'),indent=2))
 start=time.perf_counter();rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for f in as_completed([pool.submit(worker,s) for s in cfg['experiments']['seeds']]):
   rows.extend(f.result());pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
 (out/'complete.json').write_text(json.dumps(dict(runs=len(rows),elapsed_seconds=time.perf_counter()-start)))
