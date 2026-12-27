"""Independent accounting audit of exported Euclidean-frontier allocations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def audit(out):
    rows=[]
    for wp in sorted(out.glob('workload_*.npz')):
        seed=int(wp.stem.split('_')[-1]);w=np.load(wp)
        a,o=w['pair_a'],w['pair_o'];q=w['q'];sizes=w['sizes'];D=float(w['D']);B0=float(w['B0'])
        for mp in sorted(out.glob(f'seed{seed}_*_metrics.json')):
            stem=mp.name[:-len('_metrics.json')];m=json.loads(mp.read_text())
            s=np.load(out/(stem+'_solution.npz'));u=s['refresh'];menu=s['menu'];d=pd.read_csv(out/(stem+'_assignment.csv'))
            i=d.pair.to_numpy(int);r=d.relay.to_numpy(int);rate=d.rate.to_numpy();obj=o[i];agent=a[i];fresh=r<0
            h=np.empty(len(d));h[fresh]=w['fresh_hops'][agent[fresh],obj[fresh]];h[~fresh]=w['relay_hops'][agent[~fresh],r[~fresh]]
            byte=(np.sum(rate*sizes[obj]*h)+np.sum(u*sizes[None,:]*w['refresh_hops']))/B0
            risks=np.zeros(len(d));g=w['gamma'][i[~fresh]];den=u[r[~fresh],obj[~fresh]]+g
            risks[~fresh]=np.divide(g,den,out=np.zeros_like(g),where=den>0)
            err=float(np.sum(w['psi'][i]*rate*risks)/D)
            store=np.bincount(obj[fresh],weights=rate[fresh],minlength=len(sizes))+u.sum(axis=0)
            served=np.bincount(i,weights=rate,minlength=len(q));cons=np.max(np.abs(served+s['dropped_rates']-q))
            rows.append(dict(seed=seed,run=stem,bytes_error=abs(byte-m['bytes_norm']),risk_error=abs(err-m['error']),store_excess=float(np.max(store-w['store'])),demand_error=cons,memory_excess=float(np.max((menu*sizes).sum(axis=1)-w['memory']))))
    df=pd.DataFrame(rows);df.to_csv(out/'independent_audit.csv',index=False)
    result=dict(runs=len(df),max_bytes_error=float(df.bytes_error.max()),max_risk_error=float(df.risk_error.max()),max_store_excess=float(df.store_excess.max()),max_demand_error=float(df.demand_error.max()),max_memory_excess=float(df.memory_excess.max()))
    assert len(df)==600 and df.bytes_error.max()<1e-10 and df.risk_error.max()<1e-10 and df.store_excess.max()<1e-7 and df.demand_error.max()<1e-7 and df.memory_excess.max()<1e-6
    result['passed']=True;(out/'audit_summary.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
    audit(Path('0_revision/experiments/main_euclidean_frontier'))
