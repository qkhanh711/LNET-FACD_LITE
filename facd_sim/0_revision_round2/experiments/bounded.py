"""Use verified integer incumbents under a common node budget in overloaded networks."""
import network,lfu
from common import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.optimize._highspy import _core as H
from scipy import sparse
hard=['source08','source05','link04']
def integer(L,c,lower=None,upper=None,extra=None,extra_rhs=None):
    lo=np.zeros(L.n) if lower is None else lower.copy()
    hi=np.ones(L.n) if upper is None else upper.copy()
    integ=np.ones(L.n,dtype=np.int32);integ[L.nx:L.drop_start]=0
    A=sparse.vstack([L.A,L.E]+([] if extra is None else [extra]),format='csc')
    lb=np.r_[np.full(L.A.shape[0],-np.inf),np.ones(L.I.pairs)]
    ub=np.ones(len(lb))
    if extra is not None:lb=np.r_[lb,-np.inf];ub=np.r_[ub,extra_rhs]
    key=(L.menu.tobytes(),lo.tobytes(),hi.tobytes(),c.tobytes(),extra_rhs)
    if key in cache:return cache[key].copy()
    h=H._Highs()
    for k,v in dict(output_flag=False,threads=1,mip_max_nodes=64,mip_rel_gap=1e-9,mip_feasibility_tolerance=1e-8,time_limit=(.75 if L.I.metadata['capacity_factor']==.4 else 15.)).items():
        assert h.setOptionValue(k,v)==H.HighsStatus.kOk
    assert h.passModel(L.n,len(lb),A.nnz,1,1,0.,c,lo,hi,lb,ub,A.indptr,A.indices,A.data,integ)==H.HighsStatus.kOk
    start=lo.copy();start[L.drop_start:]=1
    if extra is not None:
        start=cache[(L.menu.tobytes(),lo.tobytes(),hi.tobytes(),L.drop_cost.tobytes(),None)].copy()
    def valid(z):
        return np.all(z>=lo-1e-8) and np.all(z<=hi+1e-8) and np.all(A@z<=ub+1e-8) and np.all(A@z>=lb-1e-8)
    assert valid(start)
    h.setSolution(L.n,np.arange(L.n,dtype=np.int32),start)
    h.run()
    info=h.getInfo()
    sol=h.getSolution()
    z=np.array(sol.col_value)
    z[integ==1]=z[integ==1].round()
    z[integ==0]=np.clip(z[integ==0],lo[integ==0],hi[integ==0])
    fallback=not sol.value_valid or not valid(z) or c@z>c@start+1e-9
    if fallback:z=start
    assert valid(z)
    stats.append(dict(stage='admission' if extra is None else 'cost',nodes=info.mip_node_count,status=str(h.getModelStatus()).split('.')[-1],value=c@z,bound=info.mip_dual_bound,gap_abs=max(0.,c@z-info.mip_dual_bound),fallback=fallback))
    cache[key]=z.copy()
    return z
def test(j):
    global stats,cache
    cache={};stats=[]
    S.integer_optimize=integer
    network.out=lfu.out=out/'bounded'
    log=out/'bounded'/('_'.join(map(str,j))+'.csv')
    if len(j)==2:lfu.run(j)
    else:network.work(j)
    if stats:pd.DataFrame(stats).to_csv(log,index=False)
if __name__=='__main__':
    (out/'bounded/network').mkdir(exist_ok=True,parents=True)
    jobs=[(c,s) for c in hard for s in seeds]+[(c,s,m,b) for c in hard for s in seeds for m in ['none','popularity','facd','nodag'] for b in network.betas]
    with ProcessPoolExecutor(13) as pool:
        futures={pool.submit(test,j):j for j in jobs}
        for f in as_completed(futures):
            print(futures[f],f.exception(),flush=True)
    assert all(f.exception() is None for f in futures)
