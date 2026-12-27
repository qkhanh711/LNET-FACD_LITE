"""Longer-horizon and mixed-sensitivity transform diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .model import make_instance
from .solver import solve
from .run import save_run


def run_checks(out):
    out=Path(out);rows=[]
    for seed in [17,42,137,211,307]:
        for label,cap,store in [('default',1.2,1.2),('link_stress',.7,1.2),('store_stress',1.2,.5)]:
            I=make_instance(seed=seed,capacity_factor=cap,store_factor=store)
            L,z,m,log=solve(I,beta=.3,iterations=100)
            save_run(out,f'long_{label}_{seed}',I,L,z,m,log)
            at30=log[29]['best_objective'];final=log[-1]['best_objective']
            rows.append(dict(condition=label,best_objective_30=at30,best_objective_100=final,relative_change_after_30=(at30-final)/max(abs(at30),1e-12),final_trial_max_link_violation=log[-1]['trial_max_link_violation'],final_max_link_price=log[-1]['max_link_price'],**m))
            print('long-horizon',seed,label,flush=True)
    pd.DataFrame(rows).to_csv(out/'long_horizon_diagnostic.csv',index=False)
    rng=np.random.default_rng(582);transforms=[]
    for case in range(40):
        mu=10**rng.uniform(-3,-.5);u=mu*10**rng.uniform(-1,1)
        kappa=rng.uniform(.05,1,8);weights=rng.random(8);weights/=weights.sum()
        age=rng.exponential(1/u,200000);lag=rng.poisson(mu*age)
        obs=np.zeros(len(lag))
        for k,w in zip(kappa,weights):obs+=w*(1-np.exp(-k*lag))
        gamma=mu*(1-np.exp(-kappa));theory=float(weights@(gamma/(u+gamma)));estimate=float(obs.mean());se=float(obs.std(ddof=1)/np.sqrt(len(obs)))
        transforms.append(dict(case=case,mu=mu,u=u,query_epochs=len(obs),heterogeneous_agents=len(kappa),theory=theory,empirical=estimate,absolute_error=abs(estimate-theory),standard_error=se,z_score=(estimate-theory)/se))
    df=pd.DataFrame(transforms);df.to_csv(out/'heterogeneous_transform_mc.csv',index=False)
    summary=dict(long_horizon_runs=len(rows),max_additional_improvement_after_30=float(pd.DataFrame(rows).relative_change_after_30.max()),transform_cases=len(df),query_epochs_per_case=200000,max_absolute_transform_error=float(df.absolute_error.max()),max_transform_standardized_error=float(df.z_score.abs().max()),interpretation='Empirical diagnostics only; no convergence theorem or application-calibration claim.')
    (out/'additional_checks_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    import sys
    print(json.dumps(run_checks(sys.argv[1]),indent=2))
