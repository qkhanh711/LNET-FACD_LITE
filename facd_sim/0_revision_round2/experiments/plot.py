from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import itertools
figdir=out/'plots'
figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'axes.axisbelow':True,'pdf.fonttype':42,'mathtext.fontset':'dejavuserif'})
colors=['#006598','#c55517','#087a59','#7f479a','#725328','#657081']
def save(fig,name):
    for ext in ('pdf','png'):fig.savefig(figdir/(name+'.'+ext),dpi=320,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def stat(x):
    return x.mean(),2.77645*x.sem()
def diagnostics():
    base=root/'0_revision/experiments/single_service_v1'
    frames=[]
    fig,axes=plt.subplots(1,3,figsize=(9,2.55),layout='constrained')
    for k,(condition,name) in enumerate(zip(['default','bottleneck','storestress'],['Reference','Bottleneck','Source stress'])):
        runs=[]
        for s in seeds:
            v=pd.read_csv(base/f'long_{condition}_{s}_iterations.csv')
            assert len(v)==100
            v['round']=v.iteration+1;v['seed']=s;v['condition']=condition
            v['pre']=v[['trial_max_link_violation','trial_max_store_violation']].max(axis=1)
            v['post']=v[['max_capacity_violation','max_store_violation']].max(axis=1)
            runs.append(v);frames.append(v)
        d=pd.concat(runs).groupby('round').mean(numeric_only=True)
        ax=axes[k]
        ax.plot(d.index,d.objective,color=colors[1],lw=1,label='Current')
        ax.plot(d.index,d.best_objective,color=colors[0],lw=1.5,ls='--',label='Retained')
        ax.axvline(30,color='0.4',ls=':',lw=.9)
        ax.set(title=name,xlabel='Iteration',xlim=(1,100))
        if k==0:ax.set_ylabel('Mean objective');ax.legend(fontsize=8)
    logs=pd.concat(frames);logs.to_csv(out/'convergence.csv',index=False)
    save(fig,'convergence')
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.75),layout='constrained')
    for i,(k,v) in enumerate(logs.groupby('condition')):
        u=v.groupby('round').mean(numeric_only=True)
        ax[0].plot(u.index,u.pre,label={'default':'Reference','bottleneck':'Bottleneck','storestress':'Source stress'}[k],color=colors[i],lw=1.2)
    assert logs.post.max()<1e-6
    ax[0].plot(u.index,np.zeros(len(u)),'k--',label='After repair (all)',lw=1)
    ax[0].legend(fontsize=7,loc='upper right')
    ax[0].set(xlabel='Iteration',ylabel='Mean peak excess / capacity',ylim=(-.06,1.95))
    rows=[]
    for seed,init,step in itertools.product(seeds,['zero','mutation','cap','random'],[.1,.5,1.]):
        v=pd.read_csv(base/f'init_{seed}_{init}_{step}_iterations.csv')
        assert len(v)==30
        rows.append(dict(seed=seed,initial=init,step=step,objective=v.best_objective.iloc[-1]))
    ini=pd.DataFrame(rows);ini.to_csv(out/'initialization.csv',index=False)
    for k,step in enumerate([.1,.5,1.]):
        means=[];errs=[]
        for init in ['zero','mutation','cap','random']:
            g=ini[(ini.initial==init)&(ini.step==step)]
            m,e=stat(g.objective);means.append(m);errs.append(e)
        ax[1].errorbar(np.arange(4)+(k-1)*.16,means,yerr=errs,fmt=['o','s','^'][k],capsize=2,color=colors[k],label=str(step),ms=4)
    ax[1].set_xticks(range(4),['Zero','Mutation','Cap','Random'])
    ax[1].set(ylabel='Retained objective at iteration 30',xlabel='Initial refresh rate')
    ax[1].legend(ncol=3,fontsize=7,title='Step coefficient',title_fontsize=8,handlelength=1,columnspacing=.7)
    save(fig,'feasibility_initialization')
def scaling():
    d=pd.read_csv(out/'scale.csv');assert len(d)==35
    g=d.groupby('N')
    summary=g.mean().drop(columns='seed')
    summary['ci_seconds']=2.77645*g.seconds.sem()
    summary.to_csv(out/'scale_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.6),layout='constrained')
    for k,(var,title) in enumerate([('seconds','30-round time (ms)'),('peak_process_MiB','Peak process RSS (MiB)')]):
        x=summary.index;mul=1000 if k==0 else 1
        axes[k].errorbar(x,summary[var]*mul,yerr=g[var].sem()*2.77645*mul,fmt='o-',capsize=3,color=colors[k],ms=4)
        axes[k].set(xlabel='Agents',ylabel=title,xscale='log')
        axes[k].set_xticks(x,x,rotation=35);axes[k].minorticks_off()
    save(fig,'runtime')
def replay():
    d=pd.read_csv(out/'ai.csv')
    assert len(d)==740 and not d.duplicated(['workload','method','seed','beta','split']).any()
    v=d[d.split=='test']
    rows=[]
    # Randomize between adjacent cost points to target the same expected cost.
    metrics=['cost','agent_flip','flip','task_error','fresh_error','lag_over48']
    for (w,s,m),a in v.groupby(['workload','seed','method']):
        a=a.sort_values(['cost','beta']).drop_duplicates('cost')
        for budget in [.58,.60,.62,.65,.70,.75,.80,.85,.90,1.]:
            if a.cost.min()>budget:continue
            if a.cost.max()<budget:
                # Mix with always-fresh to reach the requested expected budget.
                fresh=a.iloc[-1].copy();fresh['beta']=-1;fresh['cost']=1;fresh['task_error']=fresh.fresh_error
                fresh['flip']=fresh['agent_flip']=fresh['lag_over48']=0
                a=pd.concat([a,pd.DataFrame([fresh])])
            left=a[a.cost<=budget].iloc[-1];right=a[a.cost>=budget].iloc[0]
            weight=0 if right.cost==left.cost else (budget-left.cost)/(right.cost-left.cost)
            row={col:left[col]*(1-weight)+right[col]*weight for col in metrics}
            assert abs(row['cost']-budget)<1e-7
            rows.append(dict(workload=w,seed=s,method=m,budget=budget,lo=left.beta,hi=right.beta,p_hi=weight,**row))
    x=pd.DataFrame(rows);assert len(x)==400
    x['loss']=x.task_error-x.fresh_error
    x.to_csv(out/'matched.csv',index=False)
    g=x.groupby(['workload','method','budget'])
    mean=g[metrics+['loss']].mean()
    for col in ['task_error','flip','loss','agent_flip']:mean[col+'_ci']=g[col].sem()*2.77645
    mean.to_csv(out/'matched_summary.csv')
    p=x.pivot(index=['workload','seed','budget'],columns='method',values=['flip','task_error','agent_flip'])
    diff=p.xs('FACD',axis=1,level=1)-p.xs('Calibrated',axis=1,level=1)
    diff.groupby(['workload','budget']).agg(['mean','sem']).to_csv(out/'paired_gap.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.3,5.05),layout='constrained')
    for i,w in enumerate(['Air','Bike']):
        for j,metric in enumerate(['flip','loss']):
            ax=axes[i,j]
            for k,(m,label) in enumerate(zip(['FACD','Calibrated','Popularity','TTL'],['FACD-Lite','Calibrated','Popularity','LFU-TTL'])):
                u=mean.loc[w,m]
                ax.plot(u.index,100*u[metric],['o-','s--','^-.','D:'][k],label=label,color=colors[k],ms=3,lw=1.3)
            if j:ax.axhline(0,color='.2',lw=.6)
            ax.set(ylabel=['Decision disagreement (%)','Task error change (pp)'][j],title=['Air quality','Bike demand'][i])
            if i:ax.set_xlabel('Expected normalized traffic cost')
            if not i and not j:ax.legend(fontsize=7)
    save(fig,'model_mismatch')
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.7),layout='constrained')
    for ax,w in zip(axs,['Air','Bike']):
        for k,method in enumerate(['FACD','Calibrated']):
            u=v[(v.method==method)&(v.workload==w)].groupby('beta').mean(numeric_only=True)
            ax.scatter(u.predicted*100,u.agent_flip*100,color=colors[k],label=method,marker=['o','^'][k],s=20)
        ax.plot([0,5],[0,5],'k--',lw=.9,label='Equality')
        ax.set(xlabel='Modeled pair risk (%)',ylabel='Observed agent disagreement (%)',title=w)
        ax.legend(fontsize=7)
    save(fig,'risk_calibration')
if __name__=='__main__':
    diagnostics();scaling();replay()
