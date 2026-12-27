"""Paired price-residual comparison; all controller settings except residual rule match."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import make_instance
from .solver import solve
from .run import save_run

out=Path('0_revision/experiments')/'r1c1_convergence'
out.mkdir(parents=True)
seeds=[17,42,137,211,307]; rows=[]; frames=[]
for condition,bottleneck in [('default',False),('bottleneck',True)]:
    for seed in seeds:
        I=make_instance(seed=seed,capacity_factor=1.2,store_factor=1.2,bottleneck=bottleneck)
        I.save(out/f'instance_{condition}_{seed}.npz')
        for rule in ['repaired','trial']:
            L,z,m,logs=solve(I,beta=.3,iterations=200,price_rule=rule)
            save_run(out,f'{condition}_{seed}_{rule}',I,L,z,m,logs)
            d=pd.DataFrame(logs); d['condition']=condition; d['seed']=seed; d['rule']=rule
            frames.append(d)
            rows.append(dict(condition=condition,seed=seed,rule=rule,final_best_objective=m['objective'],final_drop=m['drop_fraction'],last50_objective_range=d.objective.tail(50).max()-d.objective.tail(50).min(),last50_trial_violation=d.trial_max_link_violation.tail(50).max(),last50_menu_changes=int(d.menu_changes.tail(50).sum()),last_price=d.max_link_price.iloc[-1],max_post_violation=max(d.max_capacity_violation.max(),d.max_store_violation.max())))
        print(condition,seed,'finished',flush=True)
all_df=pd.concat(frames,ignore_index=True); all_df.to_csv(out/'all_iterations.csv',index=False)
summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False)
panels=[('objective','Repaired candidate objective'),('best_objective','Retained candidate objective'),('trial_max_link_violation','Trial link violation (normalized)'),('max_link_price','Maximum link price'),('max_store_price','Maximum source price'),('drop_fraction','Dropped demand fraction')]
for condition in ['default','bottleneck']:
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,(metric,label) in zip(axes.flat,panels):
        for rule,color,title in [('repaired','#d95f02','Old: post-repair residual'),('trial','#1b70a6','Corrected: pre-repair residual')]:
            d=all_df[(all_df.condition==condition)&(all_df.rule==rule)]
            g=d.groupby('iteration')[metric]; x=np.arange(1,201)
            ax.plot(x,g.median(),color=color,label=title,linewidth=1.4)
            ax.fill_between(x,g.min(),g.max(),color=color,alpha=.14)
        ax.set(xlabel='Iteration',ylabel=label);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'{condition.capitalize()}: paired runs, beta=0.3; median and min–max across 5 seeds')
    fig.tight_layout();fig.savefig(out/f'{condition}_convergence.png',dpi=180);fig.savefig(out/f'{condition}_convergence.pdf');plt.close(fig)
manifest=dict(iterations=200,beta=.3,seeds=seeds,conditions=['default','bottleneck'],comparison='Only price residual rule differs; same instance, initialization, menu rule, repair and step sizes.',source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('reviewer_revision/solver.py'),Path('reviewer_revision/model.py'),Path(__file__)]})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('OUTPUT',out)
print(summary.to_string(index=False))
