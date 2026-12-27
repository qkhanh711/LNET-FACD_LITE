"""Measured-data, learned-agent sensor-monitoring validation, not LLM calibration.
Three ridge-regression agents predict next-hour pollutant concentrations from
8 sensor channels; a coordinator ORs their training-quantile alarm decisions.
Version lag replaces exactly one context channel at a time. All sensor versions
are hourly, so v is both a version count and elapsed hours for this experiment.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar,least_squares

LAGS=np.array([0,1,2,4,8,12,24,48])


def pava(y):
    vals=[];counts=[]
    for v in y:
        vals.append(float(v));counts.append(1)
        while len(vals)>1 and vals[-2]>vals[-1]:
            c=counts[-2]+counts[-1];v=(vals[-2]*counts[-2]+vals[-1]*counts[-1])/c
            vals[-2:]=[v];counts[-2:]=[c]
    return np.repeat(vals,counts)


def validate_application(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).parent/'data'/'AirQualityUCI.csv'
    if not src.exists():raise FileNotFoundError('Download the public UCI data first; no synthetic replacement is allowed.')
    df=pd.read_csv(src,sep=';',decimal=',').dropna(subset=['Date','Time'])
    # Retain the original hourly index; never compress away missing readings.
    times=pd.to_datetime(df['Date']+' '+df['Time'],format='%d/%m/%Y %H.%M.%S')
    features=['PT08.S1(CO)','PT08.S2(NMHC)','PT08.S3(NOx)','PT08.S4(NO2)','PT08.S5(O3)','T','RH','AH']
    targets=['CO(GT)','NO2(GT)','C6H6(GT)']
    X=df[features].to_numpy(float);Y=df[targets].to_numpy(float)
    X[X==-200]=np.nan;Y[Y==-200]=np.nan
    # Predict measured next-hour target; no future readings enter context.
    y=np.roll(Y,-1,axis=0);y[-1]=np.nan
    n=len(X);t=np.arange(n);b1=int(.5*n);b2=int(.75*n);guard=72
    timearray=times.to_numpy();hour=np.timedelta64(1,'h')
    next_valid=np.r_[np.diff(timearray)==hour,False]
    train=(t<b1-1)&np.isfinite(X).all(axis=1)&np.isfinite(y).all(axis=1)&next_valid
    mean=np.mean(X[train],axis=0);sd=np.std(X[train],axis=0);sd=np.maximum(sd,1e-10)
    standard=(X-mean)/sd
    design=np.c_[np.ones(train.sum()),standard[train]]
    penalty=np.eye(design.shape[1])*.01;penalty[0,0]=0
    coef=np.linalg.solve(design.T@design+penalty,design.T@y[train])
    thresholds=np.quantile(y[train],.75,axis=0)
    fresh_pred=np.c_[np.ones(n),standard]@coef
    fresh_alarm=fresh_pred>=thresholds
    truth=y>=thresholds
    fresh_actions=np.c_[fresh_alarm,np.any(fresh_alarm,axis=1)]
    truth_actions=np.c_[truth,np.any(truth,axis=1)]
    allrows=[];eventrows=[];curve_rows=[];fitrows=[]
    for channel in range(len(features)):
        split_events={}
        for split,(left,right) in {'calibration':(b1+guard,b2-1),'test':(b2+guard,n-1)}.items():
            # Same timestamps at every lag for a paired lag curve.
            ids=np.arange(left,right)
            valid=np.isfinite(X[ids]).all(axis=1)&np.isfinite(y[ids]).all(axis=1)&next_valid[ids]
            for lag in LAGS:
                valid &= np.isfinite(X[ids-lag,channel])
                valid &= (timearray[ids]-timearray[ids-lag])==lag*hour
            ids=ids[valid]
            split_events[split]={}
            for lag in LAGS:
                stale=standard[ids].copy();stale[:,channel]=standard[ids-lag,channel]
                pred=np.c_[np.ones(len(ids)),stale]@coef
                alarms=pred>=thresholds;actions=np.c_[alarms,np.any(alarms,axis=1)]
                flips=actions!=fresh_actions[ids];errors=actions!=truth_actions[ids]
                split_events[split][int(lag)]=(ids,flips,errors)
                for agent in range(4):
                    allrows.append(dict(channel=features[channel],agent=targets[agent] if agent<3 else 'coordinator',split=split,lag=int(lag),n=len(ids),flip_rate=float(flips[:,agent].mean()),task_error=float(errors[:,agent].mean()),fresh_task_error=float((fresh_actions[ids,agent]!=truth_actions[ids,agent]).mean())))
                    for j,idx in enumerate(ids):
                        eventrows.append((features[channel],agent,split,int(lag),int(idx),str(times.iloc[idx]),int(flips[j,agent]),int(errors[j,agent])))
        for agent in range(4):
            cal=np.array([split_events['calibration'][int(l)][1][:,agent].mean() for l in LAGS])
            test=np.array([split_events['test'][int(l)][1][:,agent].mean() for l in LAGS])
            def fun(k):return float(np.mean((1-np.exp(-k*LAGS)-cal)**2))
            opt=minimize_scalar(fun,bounds=(0,5),method='bounded',options={'xatol':1e-12})
            kappa=float(opt.x) if fun(opt.x)<fun(0) else 0.
            exp=1-np.exp(-kappa*LAGS);iso=pava(cal)
            # Saturating alternative tests whether the fixed unit-asymptote curve is too restrictive.
            fit=least_squares(lambda z:z[0]*(1-np.exp(-z[1]*LAGS))-cal,[max(cal.max(),.01),.1],bounds=([0,0],[1,5]))
            sat=fit.x[0]*(1-np.exp(-fit.x[1]*LAGS))
            mse=float(np.mean((exp-test)**2));rmse=float(np.sqrt(mse))
            ids=split_events['test'][0][0];days=(ids//24);unique_days=np.unique(days)
            rng=np.random.default_rng(1700+channel*4+agent);boot=[]
            binary=np.stack([split_events['test'][int(l)][1][:,agent] for l in LAGS],axis=1)
            for _ in range(200):
                sampled=rng.choice(unique_days,len(unique_days),replace=True)
                indices=np.concatenate([np.flatnonzero(days==d) for d in sampled])
                obs=binary[indices].mean(axis=0);boot.append(np.sqrt(np.mean((exp-obs)**2)))
            fitrows.append(dict(channel=features[channel],agent=agent,kappa=kappa,saturation=float(fit.x[0]),saturating_kappa=float(fit.x[1]),test_curve_rmse=rmse,rmse_ci_low=float(np.quantile(boot,.025)),rmse_ci_high=float(np.quantile(boot,.975)),monotone_curve_rmse=float(np.sqrt(np.mean((iso-test)**2))),saturating_curve_rmse=float(np.sqrt(np.mean((sat-test)**2))),zero_predictor_rmse=float(np.sqrt(np.mean(test**2))),test_brier=float(np.mean((binary-exp[None,:])**2)),test_monotonicity_violations=int(np.sum(np.diff(test)<-1e-12))))
            for lag_value,cal_value,test_value,exp_value,iso_value,sat_value in zip(LAGS,cal,test,exp,iso,sat):curve_rows.append(dict(channel=features[channel],agent=agent,lag=int(lag_value),calibration_flip=cal_value,test_flip=test_value,exponential=exp_value,monotone=iso_value,saturating=sat_value))
    pd.DataFrame(allrows).to_csv(output/'application_rates.csv',index=False)
    pd.DataFrame(eventrows,columns=['channel','agent','split','lag','row_id','timestamp','flipped','task_wrong']).to_csv(output/'application_events.csv.gz',index=False,compression='gzip')
    fits=pd.DataFrame(fitrows);fits.to_csv(output/'application_fits.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(output/'application_curves.csv',index=False)
    np.savez(output/'application_model.npz',coefficients=coef,mean=mean,sd=sd,alarm_thresholds=thresholds)
    summary=dict(dataset='UCI Air Quality, DOI 10.24432/C59K5F',rows=n,training_rows=int(train.sum()),train_end=b1-1,calibration_start=b1+guard,test_start=b2+guard,guard_hours=guard,features=features,targets=targets,agents='three learned ridge-regression predictors plus OR coordinator',threshold='training-set 75th percentile; experimental alarm, not a regulatory threshold',version='one hourly context-channel update; fixed-period trace, not Poisson assumption',mean_test_curve_rmse=float(fits.test_curve_rmse.mean()),max_test_curve_rmse=float(fits.test_curve_rmse.max()),mean_monotone_rmse=float(fits.monotone_curve_rmse.mean()),mean_saturating_rmse=float(fits.saturating_curve_rmse.mean()),mean_zero_rmse=float(fits.zero_predictor_rmse.mean()),nonmonotone_agent_channel_curves=int((fits.test_monotonicity_violations>0).sum()),scope='Measured-data application-layer sensitivity test on a constructed learned-agent pipeline. Not an LLM workload, not validation of Poisson mutations, and not universal support for the assumed exponential curve.')
    (output/'application_summary.json').write_text(json.dumps(summary,indent=2))
    return summary
