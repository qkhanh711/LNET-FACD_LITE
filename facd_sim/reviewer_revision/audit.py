"""Independent exported-solution audit using explicit paths, without Layout matrices."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def audit_outputs(out):
    out=Path(out);rows=[]
    for p in sorted(out.glob('*_metrics.json')):
        name=p.name[:-len('_metrics.json')];metrics=json.loads(p.read_text())
        seed=metrics['seed'];tag=name.split(f'_{seed}_',1)[0]
        instance=out/f'instance_{tag}_{seed}.npz'
        if not instance.exists():continue
        data=np.load(instance,allow_pickle=True);sol=np.load(out/(name+'_solution.npz'))
        menu=sol['menu'];u=sol['refresh'];dropped=sol['dropped_rates'];z=sol['z']
        q=data['q'];aa=data['pair_a'];oo=data['pair_o'];sizes=data['sizes'];gamma=data['gamma'];psi=data['psi']
        link=np.zeros(len(data['capacity']));store=np.zeros(len(data['store']));served=np.zeros(len(q));risk=0.;cursor=0
        for i,o in enumerate(oo):
            for r in [-1]+list(np.flatnonzero(menu[:,o])):
                rate=q[i]*z[cursor];cursor+=1;served[i]+=rate
                path=data['fresh_paths'][i] if r==-1 else data['relay_paths'][r][i]
                for e in path:link[int(e)]+=rate*sizes[o]
                if r==-1:store[o]+=rate
                elif gamma[i]>0:risk+=psi[i]*rate*gamma[i]/(u[r,o]+gamma[i])
        for r,o in np.argwhere(menu):
            store[o]+=u[r,o]
            for e in data['refresh_paths'][r][o]:link[int(e)]+=u[r,o]*sizes[o]
        cap=data['capacity'];quota=data['store'];memory=(menu*sizes).sum(axis=1)
        error=risk/float(data['D']);byte=link.sum()/float(data['B0']);objective=error+metrics['beta']*byte
        row=dict(run=name,max_link_violation=float(np.maximum(link/cap-1,0).max()),max_store_violation=float(np.maximum(store/np.maximum(quota,1e-12)-1,0).max()),max_memory_violation=float(np.maximum(memory/data['memory']-1,0).max()),demand_relative_residual=float(np.max(np.abs(served+dropped-q)/np.maximum(q,1e-12))),objective_difference=abs(objective-metrics['objective']),error_difference=abs(error-metrics['error']),byte_difference=abs(byte-metrics['bytes_norm']),measured_drop_difference=abs(dropped.sum()/q.sum()-metrics['drop_fraction']))
        row['passed']=max(v for k,v in row.items() if k!='run')<1e-6
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/'independent_solution_audit.csv',index=False)
    summary=dict(audited_runs=len(df),all_passed=bool(df.passed.all()),maxima={c:float(df[c].max()) for c in df if c not in ['run','passed']})
    (out/'independent_audit_summary.json').write_text(json.dumps(summary,indent=2))
    if not summary['all_passed']:raise AssertionError(summary)
    return summary

if __name__=='__main__':
    import sys
    print(json.dumps(audit_outputs(sys.argv[1]),indent=2))
