from network import *
from scipy import sparse
def run(job,fixed=False):
    cond,seed=job
    I=make(cond,seed)
    o=I.pair_o
    nearest=np.argmin([[len(path) for path in paths] for paths in I.relay_paths],axis=0)
    local=np.zeros_like(I.upper)
    np.add.at(local,(nearest,o),I.q)
    menu=np.zeros_like(local,bool)
    for r,d in enumerate(local):
        space=I.memory[r]
        for j in np.argsort(-d/I.sizes,kind='stable'):
            if d[j]>0 and I.sizes[j]<=space:
                menu[r,j]=True;space-=I.sizes[j]
    L=Layout(I,menu)
    # Reserve for all potential hits. Each hit uses its nearest eligible relay.
    dest=np.full(I.pairs,-1)
    for i,j in enumerate(o):
        dest[i]=min(np.where(menu[:,j])[0],key=lambda r:len(I.relay_paths[r][i]),default=-1)
    demand=np.zeros_like(local)
    hit=dest>=0
    np.add.at(demand,(dest[hit],o[hit]),I.q[hit])
    rows=[]
    for name,grid in [('ttl',[.25,.5,1,2,4,8,16]),('periodic',[.1,.25,.5,1,2,4,8,16])]:
        for x in grid:
            if fixed and x!=1:continue
            f=out/'network'/f'{cond}_{seed}_{name}_{x}.csv'
            if f.exists():continue
            u=np.minimum(I.upper,demand/(1+demand*x/I.mu) if name=='ttl' else x*I.mu*menu)
            z=np.zeros(L.n);L.pack_u(z,u)
            # Budget refresh first, leaving at least 20% of every resource for reads.
            u*=min(1,.8/max((L.A@z).max(),1e-10))
            L.pack_u(z,u)
            lo=np.zeros_like(z);hi=np.ones_like(z)
            lo[L.nx:L.drop_start]=hi[L.nx:L.drop_start]=z[L.nx:L.drop_start]
            hi[:L.nx]=((L.relay==-1)|(L.relay==dest[L.pair]))
            def risk(d,u):
                c=np.zeros_like(z)
                k=np.where((L.relay>=0)&(hi[:L.nx]>0))[0];i=L.pair[k];r=L.relay[k]
                t=1/np.maximum(u[r,o[i]],1e-30)
                if name=='ttl':t=np.maximum(t-1/np.maximum(d[r,o[i]],1e-30),0)
                h=I.gamma[i]*t
                v=1+np.expm1(-h)/np.maximum(h,1e-20)
                if name=='ttl':v*=1-1/(1+d[r,o[i]]*t)
                c[k]=I.q[i]*I.psi[i]*v/I.D
                return c
            # Single-service admission and refinement subject to the reserved refresh.
            first=S.integer_optimize(L,L.drop_cost,lo,hi)
            z=S.integer_optimize(L,risk(demand,u)+.3*L.B,lo,hi,sparse.csr_matrix(L.drop_cost[None,:]),float(L.drop_cost@first)+1e-10)
            if name=='ttl':
                ttl=np.maximum(1/np.maximum(u,1e-30)-1/np.maximum(demand,1e-30),0)
                d=np.zeros_like(local)
                h=(L.relay>=0)&(z[:L.nx]>.5);i=L.pair[h]
                np.add.at(d,(L.relay[h],o[i]),I.q[i])
                u=d/(1+d*ttl)
                L.pack_u(z,u)
            else:d=demand
            row=record(I,menu,z,name,x)
            row['risk']=float(risk(d,u)@z)
            row['served_risk']=row['risk']/max(1-row['weighted_drop'],1e-15)
            np.savez_compressed(f.with_suffix('.npz'),menu=menu,z=z)
            pd.DataFrame([dict(condition=cond,**row)]).to_csv(f,index=False)
    print(job,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,[(c,s) for c in conditions if c not in ('link04','source08','source05') for s in seeds]))
