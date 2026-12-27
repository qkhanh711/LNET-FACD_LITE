"""Reproduce the controlled R1.C1 residual diagnostic independently of the full suite."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import make_instance
from .solver import solve
from .run import save_run


def main():
    out = Path('0_revision/experiments') / 'r1c1'
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    traces = {}
    for seed in [17, 42, 137, 211, 307]:
        inst = make_instance(seed=seed, agents=8, objects=8, relays=2, capacity_factor=.5, store_factor=.5)
        inst.save(out / f'instance_{seed}.npz')
        for rule in ['trial', 'repaired']:
            layout, z, metrics, logs = solve(inst, iterations=30, initial_menu=np.zeros((2,8), bool), price_rule=rule)
            save_run(out, f'pricing_{seed}_{rule}', inst, layout, z, metrics, logs)
            traces[seed, rule] = pd.DataFrame(logs)
            rows.append(dict(seed=seed, rule=rule,
                max_link_price=max(x['max_link_price'] for x in logs),
                max_store_price=max(x['max_store_price'] for x in logs),
                trial_max_link_violation=max(x['trial_max_link_violation'] for x in logs),
                post_max_link_violation=max(x['max_capacity_violation'] for x in logs),
                post_max_store_violation=max(x['max_store_violation'] for x in logs),
                drop_fraction=metrics['drop_fraction']))
        a, b = traces[seed,'trial'], traces[seed,'repaired']
        assert np.allclose(a.trial_max_link_violation, b.trial_max_link_violation)
        assert np.allclose(a.max_link_price, np.cumsum(.5 / np.arange(1,31)**.6), atol=1e-10)
        assert b.max_link_price.max() < 1e-10 and b.max_store_price.max() < 1e-10
        assert max(a.max_capacity_violation.max(), a.max_store_violation.max()) < 1e-10
    df = pd.DataFrame(rows)
    df.to_csv(out/'pricing_diagnostic.csv', index=False)
    fig, axs = plt.subplots(1,2,figsize=(8,2.8))
    for rule, label in [('trial','Pre-repair residual'),('repaired','Post-repair residual')]:
        d = traces[17,rule]
        axs[0].plot(d.iteration+1,d.max_link_price,label=label)
    axs[0].set(xlabel='Iteration',ylabel='Maximum link price'); axs[0].legend(fontsize=8)
    d = traces[17,'trial']
    axs[1].plot(d.iteration+1,d.trial_max_link_violation,label='Trial')
    axs[1].plot(d.iteration+1,d.max_capacity_violation,label='After repair')
    axs[1].set(xlabel='Iteration',ylabel='Maximum normalized link violation'); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'pricing_and_feasibility.pdf'); plt.close(fig)
    sources = ['reviewer_revision/model.py','reviewer_revision/solver.py','reviewer_revision/run.py','reviewer_revision/run_r1c1.py']
    manifest = dict(command='OPENBLAS_NUM_THREADS=1 python -m reviewer_revision.run_r1c1',seeds=[17,42,137,211,307],iterations=30,checks='passed',source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(out)
    print(df.to_string(index=False))

if __name__ == '__main__':
    main()
