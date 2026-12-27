"""Isolated DAG intervention diagnostic; imports no controller and changes no model.
Uses frozen previously trained ridge agents, chronological calibration/test split.
Measures output disagreement, not probability of incorrectness. Exact enumeration
of independent binary interventions avoids Monte Carlo error. Temporal bootstrap
intervals are descriptive, conditional on the frozen predictive models.
"""
from pathlib import Path
import json, hashlib, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
BASE=ROOT/'0_revision/experiments/reviewer_validation'
meta=json.loads((BASE/'application_summary.json').read_text())
model=np.load(BASE/'application_model.npz')
src=ROOT/'reviewer_revision/data/AirQualityUCI.csv'
df=pd.read_csv(src,sep=';',decimal=',').dropna(subset=['Date','Time'])
time=pd.to_datetime(df.Date+' '+df.Time,format='%d/%m/%Y %H.%M.%S').to_numpy()
X=df[meta['features']].to_numpy(float);Y=df[meta['targets']].to_numpy(float)
X[X==-200]=np.nan;Y[Y==-200]=np.nan
y=np.roll(Y,-1,axis=0);y[-1]=np.nan
std=(X-model['mean'])/model['sd'];coef=model['coefficients'];th=model['alarm_thresholds']
alarms=(np.c_[np.ones(len(X)),std]@coef)>=th
truth=y>=th; hour=np.timedelta64(1,'h'); contiguous=np.r_[np.diff(time)==hour,False]
# Match valid rows over all channels and all lag settings, avoiding selection changes.
lags=[1,2,4,8,12,24,48]; splits={}
for name,(lo,hi) in {'calibration':(meta['calibration_start'],int(.75*len(X))-1),'test':(meta['test_start'],len(X)-1)}.items():
 ids=np.arange(lo,hi);valid=np.isfinite(X[ids]).all(1)&np.isfinite(y[ids]).all(1)&contiguous[ids]
 for lag in lags:valid &= np.isfinite(X[ids-lag]).all(1)&((time[ids]-time[ids-lag])==lag*hour)
 splits[name]=ids[valid]
# Direct intervention: flip one upstream output, holding every other input fixed.
weights={}; events={}; edge=[]
rng=np.random.default_rng(20261025)
def boot_mean_ci(values,ids):
 values=np.asarray(values,float);days=ids//24; uniq=np.unique(days)
 sums=np.array([values[days==d].sum(axis=0) for d in uniq]);counts=np.array([(days==d).sum() for d in uniq])
 samples=rng.integers(0,len(uniq),size=(2000,len(uniq)))
 means=sums[samples].sum(axis=1)/counts[samples].sum(axis=1).reshape((-1,)+(1,)*(values.ndim-1))
 return np.quantile(means,[.025,.975],axis=0)
for split,ids in splits.items():
 fresh=alarms[ids]; base=fresh.any(1); piv=[]
 for a in range(3):
  pert=fresh.copy();pert[:,a]=~pert[:,a];changed=pert.any(1)!=base
  assert np.array_equal(changed,~np.delete(fresh,a,axis=1).any(1))
  piv.append(changed)
 events[split]=np.stack(piv,axis=1);weights[split]=events[split].mean(0)
 ci=boot_mean_ci(events[split],ids)
 for a in range(3):edge.append(dict(split=split,agent=meta['targets'][a],n=len(ids),weight=weights[split][a],ci_low=ci[0,a],ci_high=ci[1,a]))
pd.DataFrame(edge).to_csv(OUT/'edge_weights.csv',index=False)
# Exact expected disagreement for state-independent Bernoulli output flips.
ids=splits['test'];fresh=alarms[ids];base=fresh.any(1)
joint=[]
for q in [.01,.05,.1,.2]:
 perrow=np.zeros(len(ids))
 for bits in itertools.product([False,True],repeat=3):
  bits=np.array(bits);prob=q**bits.sum()*(1-q)**(3-bits.sum())
  perrow+=prob*((fresh^bits).any(1)!=base)
 actual=perrow.mean(); additive_cal=q*weights['calibration'].sum(); additive_test=q*weights['test'].sum()
 ci=boot_mean_ci(perrow,ids)
 joint.append(dict(flip_probability=q,observed_downstream=actual,ci_low=ci[0],ci_high=ci[1],predicted_calibration=additive_cal,oracle_first_order=additive_test,total_workflow_observed=3*q+actual,total_workflow_predicted=3*q+additive_cal))
pd.DataFrame(joint).to_csv(OUT/'independent_joint_flips.csv',index=False)
# Natural stale-context-induced upstream changes, individually routed to coordinator.
# Each intervention changes ONLY chosen upstream output; coordinator's other inputs fresh.
rows=[]
for split,ids in splits.items():
 fresh=alarms[ids];base=fresh.any(1); target=truth[ids].any(1)
 for ch,channel in enumerate(meta['features']):
  for lag in lags:
   stale=std[ids].copy();stale[:,ch]=std[ids-lag,ch]
   altered=(np.c_[np.ones(len(ids)),stale]@coef)>=th
   for a in range(3):
    pert=fresh.copy();pert[:,a]=altered[:,a]
    upstream=pert[:,a]!=fresh[:,a];downstream=pert.any(1)!=base
    nflip=int(upstream.sum()); observed=downstream.mean();pred=weights['calibration'][a]*upstream.mean()
    rows.append(dict(split=split,agent=meta['targets'][a],channel=channel,lag=lag,n=len(ids),upstream_changes=nflip,upstream_disagreement=upstream.mean(),downstream_disagreement=observed,conditional_influence=float(downstream.sum()/nflip) if nflip else np.nan,predicted_downstream=pred,task_error_delta=float((pert.any(1)!=target).mean()-(base!=target).mean())))
pd.DataFrame(rows).to_csv(OUT/'stale_context_interventions.csv',index=False)
r=pd.DataFrame(rows);t=r[r.split=='test']; by=[]
for agent,g in t.groupby('agent',sort=False):
 by.append(dict(agent=agent,n_scenarios=len(g),mean_upstream=float(g.upstream_disagreement.mean()),mean_downstream=float(g.downstream_disagreement.mean()),mean_predicted=float(g.predicted_downstream.mean()),rmse=float(np.sqrt(np.mean((g.predicted_downstream-g.downstream_disagreement)**2))),zero_predictor_rmse=float(np.sqrt(np.mean(g.downstream_disagreement**2))),mean_task_error_delta=float(g.task_error_delta.mean())))
summary=dict(scope='Constructed measured-data ridge-agent/OR workflow; intervention sensitivity, not LLM validation or calibration of existing random network weights.',split_rows={k:len(v) for k,v in splits.items()},calibration_weights=weights['calibration'].tolist(),test_weights=weights['test'].tolist(),stale_context_results=by,joint=joint,source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [src,BASE/'application_model.npz',Path(__file__)]},bootstrap='2000 resamples of 24-hour index blocks; conditional on frozen models; no refit',all_checks_pass=True)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
np.savez_compressed(OUT/'intervention_events.npz',**{k+'_ids':v for k,v in splits.items()},**{k+'_pivotal':v for k,v in events.items()})
fig,ax=plt.subplots(1,2,figsize=(9,3.5));ix=np.arange(3)
for offset,split in [(-.17,'calibration'),(.17,'test')]:
 e=pd.DataFrame(edge);e=e[e.split==split];vals=e.weight.to_numpy();err=np.array([vals-e.ci_low.to_numpy(),e.ci_high.to_numpy()-vals]);ax[0].bar(ix+offset,vals,.34,label=split,yerr=err,capsize=3)
ax[0].set_xticks(ix,['CO','NO2','Benzene']);ax[0].set_ylabel('Coordinator change probability\ngiven forced upstream flip');ax[0].legend()
j=pd.DataFrame(joint);ax[1].plot(j.flip_probability,j.observed_downstream,'o-',label='Exact intervention expectation');ax[1].plot(j.flip_probability,j.predicted_calibration,'s--',label='Calibration-weight prediction');ax[1].plot(j.flip_probability,j.oracle_first_order,':',label='Test-weight first order');ax[1].set_xlabel('Independent upstream flip probability');ax[1].set_ylabel('Coordinator disagreement');ax[1].legend(fontsize=7)
fig.tight_layout();fig.savefig(OUT/'dag_intervention.pdf');fig.savefig(OUT/'dag_intervention.png',dpi=180)
print(json.dumps({k:v for k,v in summary.items() if k not in ['source_hashes']},indent=2))
