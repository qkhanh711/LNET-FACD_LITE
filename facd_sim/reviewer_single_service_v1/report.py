from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('0_revision/experiments/single_service_v1')
d=pd.read_csv(p/'runs.csv');ref=pd.read_csv(p/'reference.csv');runtime=pd.read_csv(p/'runtime.csv')
init=d[d.name.str.startswith('init_')].groupby('seed').objective.agg(['min','max']);init['spread_percent']=100*(init['max']-init['min'])/init['min'];init.to_csv(p/'initialization_summary.csv')
rt=runtime.groupby('kind').runtime_seconds.agg(['mean','std','count']);rt['ci95']=t.ppf(.975,rt['count']-1)*rt['std']/np.sqrt(rt['count']);rt.to_csv(p/'runtime_summary.csv')
long=[]
for f in p.glob('long_*_iterations.csv'):
 a=pd.read_csv(f);v30=a.best_objective.iloc[29];vf=a.best_objective.iloc[-1]
 long.append(dict(name=f.stem,objective30=v30,objective100=vf,drop30=a.best_drop_fraction.iloc[29],drop100=a.best_drop_fraction.iloc[-1],improvement_percent=100*(v30-vf)/max(abs(v30),1e-12),last20_range=a.objective.tail(20).max()-a.objective.tail(20).min(),last20_menus=int(a.menu_changes.tail(20).sum())))
l=pd.DataFrame(long);l.to_csv(p/'long_horizon_summary.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(9,3.3))
for ax,condition in zip(axs,['default','bottleneck']):
 a=pd.read_csv(p/f'long_{condition}_17_iterations.csv')
 ax.plot(a.iteration+1,a.objective,label='Current feasible objective',lw=1)
 ax.plot(a.iteration+1,a.best_objective,label='Retained objective',lw=1.5)
 ax.set(title=condition.capitalize()+' (seed 17)',xlabel='Iteration',ylabel='Normalized objective');ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(p/'single_service_iterations.pdf');fig.savefig(p/'single_service_iterations.png',dpi=170);plt.close(fig)
summary=dict(runs=len(d),max_fractional_pairs=int(d.fractional_pairs.max()),max_drop_fraction=float(d.drop_fraction.max()),max_store_violation=float(d.max_store_violation.max()),max_link_violation=float(d.max_capacity_violation.max()),max_demand_error=float(d.demand_conservation_error.max()),reference_cases=len(ref),max_reference_gap=float(ref.relative_gap.max()),max_heuristic_gap_bound=float(ref.heuristic_gap_bound.max()),reference_node_limit_cases=int((ref.certificate=='node_limit_with_valid_bounds').sum()),initialization_min_spread=float(init.spread_percent.min()),initialization_max_spread=float(init.spread_percent.max()),long_runs=len(l),long_oscillating=int((l.last20_range>1e-8).sum()),max_extra_improvement_percent=float(l.improvement_percent.max()),runtime=rt.reset_index().to_dict('records'))
(p/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
