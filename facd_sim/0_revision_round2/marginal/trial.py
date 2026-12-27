"""Exploratory menu-only variants of the corrected single-service controller."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'experiments'))
import network,bounded
from common import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import partial
original=S.menu_rule
integer=S.integer_optimize
def menu(I,beta,lam,nu,kind='facd',psi=None,quota=False):
    assert kind=='facd'
    psi=I.psi if psi is None else psi
    q,o=I.q,I.pair_o
    ids=[np.flatnonzero(o==j) for j in range(I.objects)]
    def path(p):
        return beta*S.path_cost(p)/I.B0+sum(lam[e]/I.capacity[e] for e in p)
    fresh=q*(I.sizes[o]*np.array([path(p) for p in I.fresh_paths])+nu[o]/np.maximum(I.store[o],1e-12))
    costs=np.empty((I.relays,I.pairs))
    overhead=np.zeros_like(I.upper)
    for r in range(I.relays):
        for j,i in enumerate(ids):
            th=I.sizes[j]*path(I.refresh_paths[r][j])+nu[j]/max(I.store[j],1e-12)
            u=S.scalar_refresh(psi[i]*q[i]/I.D,I.gamma[i],th,I.upper[r,j])
            overhead[r,j]=th*u
            g=I.gamma[i]
            costs[r,i]=q[i]*(psi[i]/I.D*np.divide(g,u+g,out=np.zeros_like(g),where=u+g>0)+I.sizes[j]*np.array([path(I.relay_paths[r][k]) for k in i]))
    # Greedy global choice. Credit only savings over the best already available route.
    best=fresh.copy();left=I.memory.copy();chosen=np.zeros_like(I.upper,bool)
    demand=np.bincount(o,q,minlength=I.objects)
    wd=np.bincount(o,q*psi,minlength=I.objects)/I.D
    priority=wd*np.maximum(0,1-I.store/np.maximum(demand,1e-12))/I.sizes if quota else np.zeros(I.objects)
    for _ in range(chosen.size):
        net=(np.array([np.bincount(o,np.maximum(0,best-c),minlength=I.objects) for c in costs])-overhead)/I.sizes
        ok=(~chosen)&(I.sizes<=left[:,None]+1e-9)
        high=np.where(ok,priority,0.).max()
        if high>0:ok &= priority==high
        net[~ok]=-np.inf
        r,j=np.unravel_index(net.argmax(),net.shape)
        if high<=0 and net[r,j]<=0:break
        chosen[r,j]=True;left[r]-=I.sizes[j];priority[j]=0
        best[ids[j]]=np.minimum(best[ids[j]],costs[r,ids[j]])
    return chosen
def task(job):
    cond,seed,mode,b=job
    tag=f'{cond}_{seed}_{mode}_{b}'
    f=here/'network'/f'{tag}.csv'
    if f.exists():return
    network.out=here
    S.menu_rule=partial(menu,quota=mode=='quota')
    bounded.cache={};bounded.stats=[]
    S.integer_optimize=bounded.integer if cond in bounded.hard else integer
    try:
        network.work((cond,seed,'facd',b))
        for suffix in ['.npz','.csv']:
            (here/'network'/f'{cond}_{seed}_facd_{b}{suffix}').replace(f.with_suffix(suffix))
        if bounded.stats:pd.DataFrame(bounded.stats).to_csv(here/f'{tag}_stats.csv',index=False)
    finally:S.menu_rule=original;S.integer_optimize=integer
def pair(j):
    c,s,b=j
    for m in (['marginal','quota'] if c.startswith('source') else ['marginal']):task((c,s,m,b))
    print(j,flush=True)
if __name__=='__main__':
    jobs=[(c,s,b) for b in [.3,.03,.1,1.] for c in (['source05','source08','default','bottleneck'] if b==.3 else ['source05','source08']) for s in seeds]
    with ProcessPoolExecutor(12) as pool:
        fs={pool.submit(pair,j):j for j in jobs}
        for f in as_completed(fs):
            if f.exception():print('ERROR',fs[f],repr(f.exception()),flush=True)
    assert all(f.exception() is None for f in fs)
