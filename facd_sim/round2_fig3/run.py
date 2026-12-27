import sys, pathlib, yaml, importlib, copy, csv, itertools, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
out=pathlib.Path(__file__).resolve().parent
root=out.parent
sys.path[:0]=[str(root),str(root.parent)]
cfg=yaml.safe_load((root/'config.yml').read_text())
grid=cfg['experiments']['figure4']
jobs=list(itertools.product(grid['agents'][::-1],grid['popularity_alpha'],cfg['experiments']['seeds']))
def worker(job):
    mode,n,alpha,seed=job
    path=out/'raw'/f'{mode}_{n}_{alpha}_{seed}.csv'
    if path.exists():return
    c=copy.deepcopy(cfg)
    c['workload'].update(agents=n,popularity_alpha=alpha)
    from workload import generate_workload
    w=generate_workload(c,seed)
    if mode=='base':
        p=importlib.import_module(root.name+'.policies')
        score=importlib.import_module(root.name+'.metrics').score_policy
        rows=[]
        for method,values in [('lfu_ttl',c['baselines']['lfu_ttl']['tau_values']),('lfu_periodic',c['baselines']['lfu_periodic']['xi_values']),('age_only_wf',c['solver']['beta_grid'])]:
            for x in values:
                policy=getattr(p,method)(w,x)
                m=score(w,policy)
                assert m['store_over_rate']<1e-7 and np.all(policy.menu@w.sizes<=w.relay_memory+1e-7)
                rows.append((method,x,0,m['error'],m['bytes_norm']))
    else:
        from corrected import sweep
        rows=sweep(w,c,n==200 and alpha==.8)
    with path.with_suffix('.tmp').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['N','alpha','seed','method','parameter','xi','risk','cost'])
        for row in rows:writer.writerow((n,alpha,seed,*row))
    path.with_suffix('.tmp').replace(path)
    print(*job,flush=True)
if __name__=='__main__':
    (out/"raw").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(worker,[(sys.argv[1],*j) for j in jobs]))
