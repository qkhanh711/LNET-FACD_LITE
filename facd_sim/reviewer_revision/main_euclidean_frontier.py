"""Main-manuscript workload and Euclidean costs; paired store-price residual ablation."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,json,time,warnings
import numpy as np
import pandas as pd
import yaml
from .model import Instance,Layout,path_cost
from .solver import solve,LP_OPTIONS
from .run import save_run

class ProxyPath(list):
    def __init__(self,cost):
        super().__init__();self.proxy_cost=float(cost)

def instance(cfg,seed):
    from workload import generate_workload
    w=generate_workload(cfg,seed);aa,oo=np.nonzero(w.active)
    fp=[ProxyPath(w.fresh_hops[a,o]) for a,o in zip(aa,oo)]
    rp=[[ProxyPath(w.relay_hops[a,r]) for a in aa] for r in range(w.n_relays)]
    up=[[ProxyPath(w.refresh_hops[r,o]) for o in range(w.n_objects)] for r in range(w.n_relays)]
    I=Instance(seed,w.n_agents,w.n_objects,w.n_relays,aa,oo,w.q[aa,oo],w.psi_true[aa,oo],w.gamma[aa,oo],w.sizes*1024,w.mu,w.refresh_cap,w.relay_memory*1024,w.store_budget,[],np.empty(0),fp,rp,up,w.always_fresh_hop_bytes*1024,w.error_denominator,dict(topology='Original Euclidean path-cost proxy; no link-capacity constraints',source_budget_factor=1.2))
    # Verify proxy byte accounting against the original Always-Fresh normalization.
    assert np.isclose(sum(I.q[i]*I.sizes[o]*path_cost(fp[i]) for i,o in enumerate(oo)),I.B0,rtol=1e-14)
    return I,w

def worker(args):
    cfg,seed,outstr,betas=args;out=Path(outstr)
    LP_OPTIONS['threads']=1
    warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*')
    I,w=instance(cfg,seed)
    np.savez_compressed(out/f'workload_{seed}.npz',pair_a=I.pair_a,pair_o=I.pair_o,q=I.q,psi=I.psi,gamma=I.gamma,sizes=I.sizes,mu=I.mu,upper=I.upper,memory=I.memory,store=I.store,fresh_hops=w.fresh_hops,relay_hops=w.relay_hops,refresh_hops=w.refresh_hops,B0=I.B0,D=I.D)
    rows=[]
    for beta in betas:
        for rule in ['repaired','trial']:
            name=f'seed{seed}_{rule}_b{beta:g}';mp=out/(name+'_metrics.json')
            if mp.exists():m=json.loads(mp.read_text())
            else:
                L,z,m,logs=solve(I,beta=beta,iterations=30,price_rule=rule)
                m.update(price_rule=rule,active_pairs=I.pairs,link_constraints_present=False)
                save_run(out,name,I,L,z,m,logs)
            rows.append(dict(rule=rule,**m))
        print(f'seed={seed} beta={beta:g} complete',flush=True)
    return rows

def plot(out,df,seeds):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import t
    df['eligible']=(df.drop_fraction<=1e-7)&(df.max_store_violation<=1e-7)
    df.to_csv(out/'raw.csv',index=False)
    agg=[]
    for (rule,beta),g in df.groupby(['rule','beta']):
        agg.append(dict(rule=rule,beta=beta,n=len(g),eligible_seeds=int(g.eligible.sum()),bytes_norm=g.bytes_norm.mean(),error=g.error.mean(),bytes_ci=t.ppf(.975,len(g)-1)*g.bytes_norm.std()/np.sqrt(len(g)),error_ci=t.ppf(.975,len(g)-1)*g.error.std()/np.sqrt(len(g))))
    a=pd.DataFrame(agg);a.to_csv(out/'aggregate.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.4,4.5));front=[];target=[]
    for rule,c,label in [('repaired','#d95f02','FACD: post-repair residual (old)'),('trial','#1b70a6','FACD: pre-repair residual (fixed)')]:
        g=a[(a.rule==rule)&(a.eligible_seeds==len(seeds))].copy()
        keep=[]
        for _,r in g.iterrows():
            keep.append(not (((g.bytes_norm<=r.bytes_norm)&(g.error<=r.error))&((g.bytes_norm<r.bytes_norm)|(g.error<r.error))).any())
        f=g.loc[keep].sort_values('bytes_norm').drop_duplicates(['bytes_norm','error']);front.append(f)
        ax.plot(f.bytes_norm,f.error,'o-',color=c,label=label,markersize=4)
        ax.errorbar(f.bytes_norm,f.error,xerr=f.bytes_ci,yerr=f.error_ci,fmt='none',ecolor=c,alpha=.25,linewidth=.7)
        valid=g[g.error<=.05]
        if len(valid):target.append(valid.sort_values('bytes_norm').iloc[0].to_dict())
    ax.axhline(.05,color='gray',ls=':',lw=.8);ax.grid(alpha=.2)
    ax.set(xlabel='Normalized bytes (Euclidean path-cost weighted)',ylabel='Workflow error',title='FACD byte–error frontier: store-price update')
    ax.legend(fontsize=8)
    fig.text(.5,.01,'200 agents · 500 objects · 20 stores · 10 relays · 20 seeds\nOriginal Euclidean costs and workload; corrected controller, 30 iterations',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,1));fig.savefig(out/'fig2b_store_repair.png',dpi=200);fig.savefig(out/'fig2b_store_repair.pdf');plt.close(fig)
    pd.concat(front).to_csv(out/'frontier.csv',index=False);pd.DataFrame(target).to_csv(out/'target_error_005.csv',index=False)
    print('RESULTS',pd.DataFrame(target).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out');parser.add_argument('--pilot',action='store_true');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    cfg=yaml.safe_load(Path('config.yml').read_text());seeds=cfg['experiments']['seeds'];betas=cfg['solver']['beta_grid']
    out=Path(args.out) if args.out else Path('0_revision/experiments')/('main_euclidean_frontier_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(workload=cfg['workload'],seeds=seeds,beta_grid=betas,controller_iterations=30,menu_period=5,price_initialization=0,step='.5/(t+1)^.6',comparison='Only store residual changes: repaired vs pre-repair trial.',scope='Exact original workload and Euclidean costs. Corrected fractional controller, heterogeneous refresh and LP repair in both arms; not the original submitted implementation. No link-price claim.',source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('workload.py'),Path('config.yml'),Path('reviewer_revision/model.py'),Path('reviewer_revision/solver.py'),Path(__file__)]})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('OUTPUT',out,flush=True)
    if args.pilot:
        print(worker((cfg,seeds[0],str(out),[1.])),flush=True);return
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(worker,(cfg,s,str(out),betas)):s for s in seeds}
        for job in as_completed(jobs):
            rows.extend(job.result());pd.DataFrame(rows).to_csv(out/'completed_seeds.csv',index=False)
            print('COMPLETED SEED',jobs[job],'runs',len(rows),'/600',flush=True)
    plot(out,pd.DataFrame(rows),seeds)
    (out/'COMPLETE.txt').write_text('All 600 runs complete. See manifest.json for scope and source hashes.\n')
if __name__=='__main__':main()
