"""Canonical fractional-rate FACD model with routed directed Clos links.
Sizes are bytes, rates are requests/s, link capacities bytes/s, memory bytes.
Normalized objective: weighted expected flip rate / D + beta * byte-hop rate / B0.
"""
from dataclasses import dataclass
from collections import deque
import importlib.util
from pathlib import Path
import numpy as np
from scipy import sparse

def path_cost(path):
    """Hop count for routed paths, original geometric cost for proxy paths."""
    return getattr(path, "proxy_cost", len(path))


@dataclass
class Instance:
    seed: int
    agents: int
    objects: int
    relays: int
    pair_a: np.ndarray
    pair_o: np.ndarray
    q: np.ndarray
    psi: np.ndarray
    gamma: np.ndarray
    sizes: np.ndarray
    mu: np.ndarray
    upper: np.ndarray
    memory: np.ndarray
    store: np.ndarray
    edges: list
    capacity: np.ndarray
    fresh_paths: list
    relay_paths: list
    refresh_paths: list
    B0: float
    D: float
    metadata: dict

    @property
    def pairs(self): return len(self.q)

    def save(self, path):
        np.savez_compressed(path, seed=self.seed, agents=self.agents, objects=self.objects,
            relays=self.relays, pair_a=self.pair_a, pair_o=self.pair_o, q=self.q, psi=self.psi,
            gamma=self.gamma, sizes=self.sizes, mu=self.mu, upper=self.upper,
            memory=self.memory, store=self.store, capacity=self.capacity,
            edges=np.array(self.edges), B0=self.B0, D=self.D,
            fresh_paths=np.array(self.fresh_paths,dtype=object),
            relay_paths=np.array(self.relay_paths,dtype=object),
            refresh_paths=np.array(self.refresh_paths,dtype=object))


def clos_routes(agents, stores, relays, source, pair_a, pair_o, k=4):
    if k < 4 or k % 2: raise ValueError('Clos k must be even and >=4')
    h=k//2;adj={}
    def connect(x,y):
        adj.setdefault(x,set()).add(y);adj.setdefault(y,set()).add(x)
    for pod in range(k):
        for e in range(h):
            for a in range(h): connect(f'e{pod}_{e}', f'g{pod}_{a}')
        for a in range(h):
            for c in range(h): connect(f'g{pod}_{a}',f'c{a}_{c}')
    # Stores in the last pod; agents/relays spread across other pods.
    for a in range(agents): connect(f'a{a}',f'e{a % (k-1)}_{(a//(k-1))%h}')
    for s in range(stores): connect(f's{s}',f'e{k-1}_{s%h}')
    for r in range(relays): connect(f'r{r}',f'e{r%(k-1)}_{(r//(k-1))%h}')
    edges=sorted((u,v) for u in adj for v in adj[u]);index={e:i for i,e in enumerate(edges)}
    cache={}
    def path(src,dst):
        if (src,dst) in cache:return cache[src,dst]
        parents={src:None};queue=deque([src])
        while queue:
            u=queue.popleft()
            if u==dst:break
            for v in sorted(adj[u]):
                if v not in parents:parents[v]=u;queue.append(v)
        nodes=[dst]
        while nodes[-1]!=src:nodes.append(parents[nodes[-1]])
        nodes.reverse();p=[index[u,v] for u,v in zip(nodes[:-1],nodes[1:])]
        cache[src,dst]=p;return p
    fresh=[path(f's{source[o]}',f'a{a}') for a,o in zip(pair_a,pair_o)]
    relay=[[path(f'r{r}',f'a{a}') for a in pair_a] for r in range(relays)]
    refresh=[[path(f's{source[o]}',f'r{r}') for o in range(len(source))] for r in range(relays)]
    return edges,fresh,relay,refresh


def make_instance(seed=17, agents=24, objects=40, relays=3, stores=4,
                  capacity_factor=1.0, store_factor=1.2, memory_fraction=.25,
                  bottleneck=False, k=4, active_objects_poisson=None, active_objects_clip=None):
    # Reuse the original query/mutation/workflow generator, but replace its path proxy.
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('facd_legacy_workload',root/'workload.py')
    import sys
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    import yaml
    cfg=yaml.safe_load((root/'config.yml').read_text())
    wc=cfg['workload'];wc.update(agents=agents,objects=objects,relays=relays,stores=stores,
        active_objects_poisson=min(8,objects) if active_objects_poisson is None else active_objects_poisson,
        active_objects_clip=[min(3,objects),min(12,objects)] if active_objects_clip is None else list(active_objects_clip),
        relay_memory_fraction=memory_fraction,store_budget_factor=store_factor)
    w=mod.generate_workload(cfg,seed)
    aa,oo=np.nonzero(w.active);sizes=w.sizes*1024.0
    edges,fp,rp,up=clos_routes(agents,stores,relays,w.source,aa,oo,k)
    baseline=np.zeros(len(edges))
    for i,path in enumerate(fp):baseline[path]+=w.q[aa[i],oo[i]]*sizes[oo[i]]
    # Include a floor for unused paths. Agent access links cannot be alleviated by caching.
    floor=max(float(baseline.max())*.15,1.)
    cap=np.maximum(baseline,floor)*capacity_factor
    for e,(src,dst) in enumerate(edges):
        if src.startswith('a') or dst.startswith('a'):cap[e]=max(cap[e],1.1*baseline[e],floor)
    if bottleneck:
        candidates=[i for i,(u,v) in enumerate(edges) if u.startswith('s') and baseline[i]>0]
        if candidates:cap[max(candidates,key=lambda j:baseline[j])]*=.35
    B0=float(sum(w.q[a,o]*sizes[o]*len(fp[i]) for i,(a,o) in enumerate(zip(aa,oo))))
    return Instance(seed,agents,objects,relays,aa,oo,w.q[aa,oo],w.psi_true[aa,oo],
        w.gamma[aa,oo],sizes,w.mu,w.refresh_cap,w.relay_memory*1024,w.store_budget,
        edges,cap,fp,rp,up,B0,float(w.error_denominator),
        dict(topology='directed k-ary fat-tree/Clos with terminal attachments',k=k,
             routing='deterministic lexicographic BFS shortest path; fixed per flow',
             capacity_factor=capacity_factor,store_factor=store_factor,
             memory_fraction=memory_fraction,bottleneck=bottleneck,
             size_unit='byte (legacy KiB multiplied by 1024)',rate_unit='1/s'))


class Layout:
    """All service fractions x, refresh fractions v=u/U, and drop fractions s."""
    def __init__(self,I,menu):
        self.I=I;self.menu=np.asarray(menu,dtype=bool)
        pair=[];relay=[]
        for i,o in enumerate(I.pair_o):
            pair.append(i);relay.append(-1)
            for r in np.flatnonzero(menu[:,o]):pair.append(i);relay.append(r)
        self.pair=np.array(pair);self.relay=np.array(relay);self.nx=len(pair)
        self.ro=np.argwhere(menu);self.nv=len(self.ro);self.n=self.nx+self.nv+I.pairs
        self.refresh_index={tuple(ro):self.nx+j for j,ro in enumerate(self.ro)}
        self.ub=np.ones(self.n)
        # Incidence matrices for normalized capacity/store constraints.
        rows=[];cols=[];vals=[];B=np.zeros(self.n)
        sr=[];sc=[];sv=[]
        for j,(i,r) in enumerate(zip(self.pair,self.relay)):
            o=I.pair_o[i];path=I.fresh_paths[i] if r<0 else I.relay_paths[r][i]
            flow=I.q[i]*I.sizes[o]
            for e in path:rows.append(e);cols.append(j);vals.append(flow/I.capacity[e])
            B[j]=flow*path_cost(path)/I.B0
            if r<0:sr.append(o);sc.append(j);sv.append(I.q[i]/max(I.store[o],1e-12))
        for j,(r,o) in enumerate(self.ro):
            v=self.nx+j;flow=I.upper[r,o]*I.sizes[o]
            for e in I.refresh_paths[r][o]:rows.append(e);cols.append(v);vals.append(flow/I.capacity[e])
            B[v]=flow*path_cost(I.refresh_paths[r][o])/I.B0
            sr.append(o);sc.append(v);sv.append(I.upper[r,o]/max(I.store[o],1e-12))
        self.link=sparse.csc_matrix((vals,(rows,cols)),shape=(len(I.edges),self.n))
        self.store=sparse.csc_matrix((sv,(sr,sc)),shape=(I.objects,self.n))
        self.A=sparse.vstack([self.link,self.store],format='csc')
        eqrows=np.r_[self.pair,np.arange(I.pairs)]
        eqcols=np.r_[np.arange(self.nx),np.arange(self.nx+self.nv,self.n)]
        self.E=sparse.csc_matrix((np.ones(len(eqrows)),(eqrows,eqcols)),shape=(I.pairs,self.n))
        self.B=B
        self.drop_start=self.nx+self.nv
        self.drop_cost=np.zeros(self.n);self.drop_cost[self.drop_start:]=I.psi*I.q/I.D

    def risk_cost(self,u,psi=None):
        I=self.I;psi=I.psi if psi is None else psi;c=np.zeros(self.n)
        mask=self.relay>=0;i=self.pair[mask];r=self.relay[mask];o=I.pair_o[i]
        g=I.gamma[i];risk=np.divide(g,u[r,o]+g,out=np.zeros_like(g),where=(u[r,o]+g)>0)
        c[np.flatnonzero(mask)]=psi[i]*I.q[i]*risk/I.D
        return c

    def unpack_u(self,z):
        u=np.zeros((self.I.relays,self.I.objects))
        for j,(r,o) in enumerate(self.ro):u[r,o]=z[self.nx+j]*self.I.upper[r,o]
        return u

    def pack_u(self,z,u):
        for j,(r,o) in enumerate(self.ro):z[self.nx+j]=u[r,o]/self.I.upper[r,o]

    def metrics(self,z,beta):
        I=self.I;u=self.unpack_u(z);link=np.asarray(self.link@z).ravel();store=np.asarray(self.store@z).ravel()
        memory=(self.menu*I.sizes).sum(axis=1)/I.memory
        risk=float(self.risk_cost(u)@z);byte=float(self.B@z)
        drop=float(np.dot(z[self.drop_start:],I.q)/I.q.sum())
        eqerr=float(np.max(np.abs(self.E@z-1)))
        return dict(objective=risk+beta*byte,error=risk,bytes_norm=byte,
            drop_fraction=drop,dropped_rate=float(z[self.drop_start:]@I.q),
            max_link_utilization=float(link.max(initial=0)),p95_link_utilization=float(np.quantile(link,.95)) if link.size else 0.0,
            mean_link_utilization=float(link.mean()) if link.size else 0.0,max_store_utilization=float(store.max()),
            mean_store_utilization=float(store.mean()),max_memory_utilization=float(memory.max()),
            max_capacity_violation=float(max(0.,(link-1).max(initial=0))),
            max_store_violation=float(max(0.,(store-1).max())),
            max_memory_violation=float(max(0.,(memory-1).max())),
            sum_capacity_violation=float(np.maximum(link-1,0).sum()),demand_conservation_error=eqerr,
            fractional_pairs=int(sum(1 for i in range(I.pairs) if np.sum(z[:self.nx][self.pair==i]>1e-6)>1)))
