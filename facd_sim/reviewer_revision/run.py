"""Run reviewer evidence, preserving all previous experiments. No hidden overwrites."""
import argparse,hashlib,json,os,platform,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from .model import make_instance,Layout
from .solver import solve,scalar_refresh
from .reference import interval_reference
from .application import validate_application

def save_run(out,name,I,L,z,m,logs):
    pd.DataFrame(logs).to_csv(out/(name+'_iterations.csv'),index=False)
    # Actual routed link loads, store requests, memory and service fractions.
    pd.DataFrame(dict(src=[e[0] for e in I.edges],dst=[e[1] for e in I.edges],capacity_bytes_s=I.capacity,
        load_bytes_s=np.asarray(L.link@z).ravel()*I.capacity,utilization=np.asarray(L.link@z).ravel())).to_csv(out/(name+'_links.csv'),index=False)
    pd.DataFrame(dict(object=np.arange(I.objects),quota_requests_s=I.store,load_requests_s=np.asarray(L.store@z).ravel()*I.store)).to_csv(out/(name+'_stores.csv'),index=False)
    pd.DataFrame(dict(relay=np.arange(I.relays),memory_bytes=I.memory,used_bytes=(L.menu*I.sizes).sum(axis=1))).to_csv(out/(name+'_memory.csv'),index=False)
    pd.DataFrame(dict(pair=L.pair,agent=I.pair_a[L.pair],object=I.pair_o[L.pair],relay=L.relay,rate=I.q[L.pair]*z[:L.nx])).to_csv(out/(name+'_assignment.csv'),index=False)
    np.savez_compressed(out/(name+'_solution.npz'),menu=L.menu,z=z,refresh=L.unpack_u(z),dropped_rates=z[L.drop_start:]*I.q)
    (out/(name+'_metrics.json')).write_text(json.dumps(m,indent=2))

def heterogeneous(out):
    rng=np.random.default_rng(93);rows=[]
    for j in range(500):
        n=int(rng.integers(1,25));g=10**rng.uniform(-6,0,n);w=rng.random(n);U=10**rng.uniform(-4,1);theta=10**rng.uniform(-3,5)
        if j%20==0:w[:]=0
        u=scalar_refresh(w,g,theta,U)
        def fun(x):return float(np.sum(w*g/(U*x+g))+theta*U*x)
        ref=minimize_scalar(fun,bounds=(0,1),method='bounded',options={'xatol':1e-13,'maxiter':1000})
        opts=[(fun(0),0),(fun(1),1),(ref.fun,ref.x)];val,x=min(opts)
        derivative=theta-float(np.sum(w*g/(u+g)**2))
        kkt=max(0.,-derivative) if u<=1e-9 else max(0.,derivative) if U-u<=1e-9 else abs(derivative)
        rows.append(dict(case=j,agents=n,U=U,theta=theta,u_bisection=u,u_reference=U*x,objective_gap=fun(u/U)-val,normalized_gap=abs(fun(u/U)-val)/max(1.,abs(val)),normalized_kkt=kkt/max(1.,theta,float(np.sum(w/g)))))
    df=pd.DataFrame(rows);df.to_csv(out/'heterogeneous_refresh.csv',index=False)
    return dict(cases=len(df),max_absolute_objective_gap=float(df.objective_gap.abs().max()),max_normalized_gap=float(df.normalized_gap.max()),max_normalized_kkt=float(df.normalized_kkt.max()))

def network(out,seeds,iterations):
    rows=[];diagnostics=[]
    conditions=[('default',1.2,1.2,False),('link_1p0',1.,1.2,False),('link_0p7',.7,1.2,False),('link_0p4',.4,1.2,False),('store_0p8',1.2,.8,False),('store_0p5',1.2,.5,False),('bottleneck',1.2,1.2,True)]
    for seed in seeds:
        for condition,cap,store,bottle in conditions:
            I=make_instance(seed=seed,capacity_factor=cap,store_factor=store,bottleneck=bottle)
            I.save(out/f'instance_{condition}_{seed}.npz')
            for method in ['facd','popularity','none','nodag']:
                for beta in [.03,.1,.3,1.]:
                    L,z,m,log=solve(I,beta=beta,iterations=iterations,menu_kind='facd' if method=='nodag' else method,psi=np.ones(I.pairs) if method=='nodag' else None)
                    name=f'{condition}_{seed}_{method}_b{beta:g}'
                    save_run(out,name,I,L,z,m,log)
                    rows.append(dict(condition=condition,method=method,**m))
            print(f'network seed={seed} condition={condition} complete',flush=True)
        # Identical fixed-menu controlled comparison isolates the residual bug.
        I=make_instance(seed=seed,agents=8,objects=8,relays=2,capacity_factor=.5,store_factor=.5)
        menu=np.zeros((2,8),bool)
        for rule in ['trial','repaired']:
            L,z,m,log=solve(I,iterations=iterations,initial_menu=menu,price_rule=rule)
            save_run(out,f'pricing_{seed}_{rule}',I,L,z,m,log)
            diagnostics.append(dict(seed=seed,rule=rule,max_link_price=max(x['max_link_price'] for x in log),max_store_price=max(x['max_store_price'] for x in log),trial_max_link_violation=max(x['trial_max_link_violation'] for x in log),post_max_link_violation=max(x['max_capacity_violation'] for x in log),post_max_store_violation=max(x['max_store_violation'] for x in log),**{k:m[k] for k in ['drop_fraction','objective']}))
    pd.DataFrame(rows).to_csv(out/'network_all_runs.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'pricing_diagnostic.csv',index=False)
    df=pd.DataFrame(rows)
    # Only zero-drop capacity-feasible candidates enter the primary target comparison.
    df['zero_drop_feasible']=(df.drop_fraction<=1e-7)&(df.max_capacity_violation<=1e-7)&(df.max_store_violation<=1e-7)
    selection=[]
    for (condition,method,seed),g in df.groupby(['condition','method','seed']):
        valid=g[g.zero_drop_feasible&(g.error<=.05)]
        if len(valid):row=valid.sort_values(['bytes_norm','beta']).iloc[0].to_dict();row['target_status']='hit'
        else:
            row=g.sort_values(['drop_fraction','error','bytes_norm']).iloc[0].to_dict();row['target_status']='no_zero_drop_target_point'
        selection.append(row)
    selected=pd.DataFrame(selection);selected.to_csv(out/'network_target_selection.csv',index=False)
    return dict(runs=len(df),zero_drop_runs=int(df.zero_drop_feasible.sum()),target_hits=int((selected.target_status=='hit').sum()),target_comparisons=len(selected),max_post_link_violation=float(df.max_capacity_violation.max()),max_post_store_violation=float(df.max_store_violation.max()),max_demand_conservation_error=float(df.demand_conservation_error.max()))

def sensitivity(out,seeds,iterations):
    rows=[]
    for seed in seeds:
        I=make_instance(seed=seed,capacity_factor=1.2)
        for initial in ['zero','mutation','cap','random']:
            for step in [.1,.5,1.]:
                L,z,m,log=solve(I,iterations=iterations,initial=initial,step=step,beta=.3)
                save_run(out,f'initial_{seed}_{initial}_{step}',I,L,z,m,log)
                rows.append(dict(step=step,**m))
    pd.DataFrame(rows).to_csv(out/'initialization_sensitivity.csv',index=False)
    runtime=[]
    for seed in seeds:
        for agents,objects,relays in [(24,40,3),(48,80,4),(96,120,6),(200,500,10)]:
            I=make_instance(seed=seed,agents=agents,objects=objects,relays=relays,capacity_factor=1.2)
            L,z,m,log=solve(I,iterations=iterations,beta=.3)
            save_run(out,f'runtime_{seed}_{agents}',I,L,z,m,log)
            runtime.append(dict(agents=agents,objects=objects,relays=relays,active_pairs=I.pairs,decision_variables=L.n,p95_round_seconds=float(np.quantile([x['round_seconds'] for x in log],.95)),**m))
            print(f'runtime seed={seed} N={agents} seconds={m["runtime_seconds"]:.3f}',flush=True)
    pd.DataFrame(runtime).to_csv(out/'runtime_scaling.csv',index=False)
    return dict(initialization_runs=len(rows),runtime_runs=len(runtime))

def reference(out,seeds):
    rows=[]
    for seed in seeds:
        for beta in [.1,.3,1.]:
            I=make_instance(seed=seed,agents=3,objects=2,relays=1,stores=1,capacity_factor=1.3,memory_fraction=.8)
            ref,inc,history=interval_reference(I,beta,node_limit=1000,gap_tolerance=.01)
            L,z,m,log=solve(I,beta,iterations=40)
            gap=(m['objective']-ref['lower_bound'])/max(abs(m['objective']),1e-12)
            rows.append(dict(seed=seed,beta=beta,heuristic_objective=m['objective'],heuristic_drop=m['drop_fraction'],heuristic_minus_reference_upper=m['objective']-ref['upper_bound'],heuristic_certified_gap_upper=gap,**ref))
            save_run(out,f'reference_heuristic_{seed}_{beta}',I,L,z,m,log)
            pd.DataFrame(history).to_csv(out/f'reference_bounds_{seed}_{beta}.csv',index=False)
            print(f'reference seed={seed} beta={beta} certificate_gap={ref["relative_gap"]:.4g}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'small_instance_reference.csv',index=False)
    return dict(instances=len(df),max_reference_gap=float(df.relative_gap.max()),max_heuristic_certified_gap_upper=float(df.heuristic_certified_gap_upper.max()))

def plots(out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(out/'heterogeneous_refresh.csv')
    fig,ax=plt.subplots();ax.scatter(df.u_reference,df.u_bisection,s=8);ax.set(xlabel='Independent scalar solver u (1/s)',ylabel='Heterogeneous bisection u (1/s)');fig.tight_layout();fig.savefig(out/'heterogeneous_refresh.pdf');plt.close(fig)
    files=sorted(out.glob('pricing_*_trial_iterations.csv'))
    if files:
        a=pd.read_csv(files[0]);b=pd.read_csv(str(files[0]).replace('_trial_','_repaired_'));fig,axs=plt.subplots(1,2,figsize=(9,3))
        for name,d in [('trial-residual correction',a),('repaired-residual bug',b)]:axs[0].plot(d.iteration,d.max_link_price,label=name)
        axs[0].set(xlabel='Iteration',ylabel='Max link multiplier');axs[0].legend(fontsize=7)
        axs[1].plot(a.iteration,a.trial_max_link_violation,label='Trial');axs[1].plot(a.iteration,a.max_capacity_violation,label='Executed');axs[1].set(xlabel='Iteration',ylabel='Max normalized link violation');axs[1].legend();fig.tight_layout();fig.savefig(out/'pricing_and_feasibility.pdf');plt.close(fig)
    init=pd.read_csv(out/'initialization_sensitivity.csv');fig,ax=plt.subplots()
    for initial,g in init.groupby('initialization'):ax.scatter([initial]*len(g),g.objective,label=initial)
    ax.set(ylabel='Best feasible objective');fig.tight_layout();fig.savefig(out/'initialization_sensitivity.pdf');plt.close(fig)
    rt=pd.read_csv(out/'runtime_scaling.csv');fig,ax=plt.subplots()
    for seed,g in rt.groupby('seed'):ax.plot(g.agents,g.runtime_seconds,'o-',label=str(seed))
    ax.set(xlabel='Agents',ylabel='Controller runtime (s)',xscale='log',yscale='log');fig.tight_layout();fig.savefig(out/'runtime_scaling.pdf');plt.close(fig)
    curves=pd.read_csv(out/'application_curves.csv');group=curves[(curves.channel=='PT08.S1(CO)')&(curves.agent==0)]
    fig,ax=plt.subplots()
    for c in ['calibration_flip','test_flip','exponential','monotone','saturating']:ax.plot(group.lag,group[c],'o-',label=c)
    ax.set(xlabel='Version lag (hourly updates)',ylabel='Decision-change probability');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'application_calibration.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--seeds',default='17,42,137,211,307');parser.add_argument('--iterations',type=int,default=30);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    seeds=[int(x) for x in args.seeds.split(',')]
    manifest=dict(command=sys.argv,seeds=seeds,iterations=args.iterations,python=sys.version,platform=platform.platform(),processor=platform.processor(),cpu_count=os.cpu_count(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,thread_environment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));summary={};start=time.perf_counter()
    for name,fn in [('heterogeneous',lambda:heterogeneous(out)),('application',lambda:validate_application(out)),('reference',lambda:reference(out,seeds)),('network',lambda:network(out,seeds,args.iterations)),('sensitivity',lambda:sensitivity(out,seeds,args.iterations))]:
        summary[name]=fn();(out/'summary.json').write_text(json.dumps(summary,indent=2));print(name,summary[name],flush=True)
    plots(out);summary['total_seconds']=time.perf_counter()-start;(out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
