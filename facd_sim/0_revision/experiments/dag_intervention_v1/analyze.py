"""Calibration conditional on a stale-context-induced upstream decision change.
All 8 channels x 7 lags weighted equally. Scenario observations share timestamps;
RMSE is descriptive across 56 conditions, not 56 independent replicates.
"""
from pathlib import Path
import pandas as pd,numpy as np,json
p=Path(__file__).resolve().parent;d=pd.read_csv(p/'stale_context_interventions.csv');out=[]
assert len(d)==336
assert (d.downstream_disagreement<=d.upstream_disagreement+1e-14).all()
for a in d.agent.unique():
 c=d[(d.agent==a)&(d.split=='calibration')];t=d[(d.agent==a)&(d.split=='test')]
 w=c.downstream_disagreement.sum()/c.upstream_disagreement.sum();pred=w*t.upstream_disagreement
 out.append(dict(agent=a,w_cal=w,w_test=t.downstream_disagreement.sum()/t.upstream_disagreement.sum(),obs_mean=t.downstream_disagreement.mean(),pred_mean=pred.mean(),rmse=np.sqrt(np.mean((pred-t.downstream_disagreement)**2)),zero_rmse=np.sqrt(np.mean(t.downstream_disagreement**2)),unit_rmse=np.sqrt(np.mean((t.upstream_disagreement-t.downstream_disagreement)**2))))
r=pd.DataFrame(out);r.to_csv(p/'matched_staleness_weights.csv',index=False)
assert ((r.w_cal>=0)&(r.w_cal<=1)).all()
# Verify independent-flip enumeration against polynomial grouped by fresh alarm count.
e=np.load(p/'intervention_events.npz');fresh_piv=e['test_pivotal'];n=len(fresh_piv)
# pivotal patterns distinguish all-zero, one-true, and >=2-true, but not 2 vs 3.
# Independently recover frozen decisions to verify all joint expectations.
root=p.parents[2];meta=json.loads((root/'0_revision/experiments/reviewer_validation/application_summary.json').read_text());m=np.load(root/'0_revision/experiments/reviewer_validation/application_model.npz')
f=pd.read_csv(root/'reviewer_revision/data/AirQualityUCI.csv',sep=';',decimal=',').dropna(subset=['Date','Time']);x=f[meta['features']].to_numpy(float);x[x==-200]=np.nan;idx=e['test_ids'];a=(np.c_[np.ones(n),(x[idx]-m['mean'])/m['sd']]@m['coefficients'])>=m['alarm_thresholds'];k=a.sum(1)
j=pd.read_csv(p/'independent_joint_flips.csv');maxdiff=0.
for row in j.itertuples():
 q=row.flip_probability;expected=np.where(k==0,1-(1-q)**3,q**k*(1-q)**(3-k)).mean();maxdiff=max(maxdiff,abs(expected-row.observed_downstream))
assert maxdiff<1e-12
(p/'audit.json').write_text(json.dumps(dict(scenarios=len(d),joint_enumeration_max_difference=maxdiff,single_intervention_downstream_subset_check=True,weights_in_unit_interval=True),indent=2))
print(r.to_string(index=False));print('Joint enumeration audit max difference:',maxdiff)
