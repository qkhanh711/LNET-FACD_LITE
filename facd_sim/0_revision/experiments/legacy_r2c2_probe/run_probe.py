from pathlib import Path
import importlib.util,sys,json,hashlib,time
import yaml
root=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('legacy_probe',root/'__init__.py',submodule_search_locations=[str(root)])
pkg=importlib.util.module_from_spec(spec);sys.modules['legacy_probe']=pkg;spec.loader.exec_module(pkg)
from legacy_probe.experiments import run_frontier
cfg=yaml.safe_load((root/'config.yml').read_text())
out=Path(__file__).resolve().parent
dirs={k:out/k for k in ['raw','tables','logs','figures']};dirs['root']=out
for p in dirs.values():p.mkdir(exist_ok=True)
paths=[root/f for f in ['config.yml','workload.py','policies.py','metrics.py','experiments.py']]
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(out/'manifest.json').write_text(json.dumps({'source_sha256':hashes,'config':cfg,'scope':'Unmodified original frontier code, all 20 original seeds. No request-response latency model. Legacy capacity_violation is not a routed-link certificate.'},indent=2))
start=time.perf_counter();result=run_frontier(cfg,dirs)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
(out/'run_result.json').write_text(json.dumps({'elapsed_seconds':time.perf_counter()-start,'result':result},indent=2))
print(json.dumps(result,indent=2))
