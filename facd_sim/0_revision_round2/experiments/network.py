from common import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import traceback
conditions={'default':{},'link1':dict(capacity_factor=1.),'link07':dict(capacity_factor=.7),'link04':dict(capacity_factor=.4),'source08':dict(store_factor=.8),'source05':dict(store_factor=.5),'bottleneck':dict(bottleneck=True),'memory05':dict(memory_fraction=.05),'memory15':dict(memory_fraction=.15)}
betas=[.03,.1,.3,1.]
def make(cond,seed):
    return make_instance(seed=seed,**dict({'capacity_factor':1.2},**conditions[cond]))
def record(I,menu,z,method,param):
    L=Layout(I,menu)
    m=L.metrics(z,.3)
    assert max(m[k] for k in ['demand_conservation_error','max_capacity_violation','max_memory_violation','max_store_violation','fractional_pairs'])<1e-6
    assert np.max(np.abs(z[:L.nx]-z[:L.nx].round()))<1e-7 and z.min()>=-1e-7 and z.max()<=1+1e-7
    wd=L.drop_cost@z
    return dict(seed=I.seed,method=method,param=param,risk=m['error'],cost=m['bytes_norm'],drop=m['drop_fraction'],weighted_drop=wd,served_risk=m['error']/max(1-wd,1e-15),link=m['max_link_utilization'],source=m['max_store_utilization'],memory=m['max_memory_utilization'])
# Deterministic subproblems repeat when assignments or prices stabilize.
repair,refine=S.repair,S.fixed_refresh_assignment
def work(args):
    cond,seed,method,b=args
    f=out/'network'/f'{cond}_{seed}_{method}_{b}.csv'
    if f.exists():return
    I=make(cond,seed)
    J=replace(I,psi=np.ones(I.pairs),D=float(I.q.sum())) if method=='nodag' else I
    cache={}
    def cached(fn):
        def call(L,x,beta):
            key=(fn,L.menu.tobytes(),x.tobytes(),beta)
            if key not in cache:cache[key]=fn(L,x,beta)
            return cache[key]
        return call
    S.repair,S.fixed_refresh_assignment=cached(repair),cached(refine)
    try:
        L,z,m,log=S.solve(J,beta=b,iterations=30,menu_kind='facd' if method=='nodag' else method)
        row=record(I,L.menu,z,method,b)
        np.savez_compressed(f.with_suffix('.npz'),menu=L.menu,z=z)
        pd.DataFrame([dict(condition=cond,**row)]).to_csv(f,index=False)
    finally:S.repair,S.fixed_refresh_assignment=repair,refine
if __name__=='__main__':
    jobs=[(c,s,m,b) for c in conditions if c not in ('link04','source08','source05') for b in betas for s in seeds for m in ('facd','nodag','popularity','none')]
    with ProcessPoolExecutor(10) as pool:
        futures={pool.submit(work,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures)):
            if f.exception():print('ERROR',futures[f],f.exception(),flush=True)
            if i%20==0:print(i,flush=True)
    assert all(f.exception() is None for f in futures)
