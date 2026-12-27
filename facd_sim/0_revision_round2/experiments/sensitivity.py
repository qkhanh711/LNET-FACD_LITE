from ai import run,ProcessPoolExecutor
from plot import *
if __name__=='__main__':
    base=pd.read_csv(out/'ai.csv')
    rows=[]
    with ProcessPoolExecutor(5) as p:
        for r in p.map(run,[(w,s,'factor_'+str(k)) for w in ['Air','Bike'] for s in seeds for k in [.25,.5,2,4]]):rows+=r
    original=base[base.method=='FACD'].copy()
    original['method']='factor_1'
    d=pd.concat([original,pd.DataFrame(rows)])
    d.to_csv(out/'sensitivity.csv',index=False)
    points=[]
    for (w,s,m),a in d.query("split=='test'").groupby(['workload','seed','method']):
        a=a.sort_values(['cost','beta']).drop_duplicates('cost')
        assert a.cost.min()<=.60 and a.cost.max()>=.60
        pt={v:np.interp(.60,a.cost,a[v]) for v in ['agent_flip','flip','task_error','fresh_error']}
        points.append(dict(workload=w,seed=s,factor=float(m.split('_')[1]),**pt))
    t=pd.DataFrame(points);t.to_csv(out/'kappa_sweep.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.75),layout='constrained')
    for i,w in enumerate(['Air','Bike']):
        a=t[t.workload==w]
        for seed,d in a.groupby('seed'):
            d=d.sort_values('factor')
            axs[i].plot(d.factor,d.flip*100,'o-',color=colors[0],alpha=.28,ms=3,lw=.8)
        means=a.groupby('factor').flip.mean()
        axs[i].plot(means.index,means.values*100,'o-',color=colors[0],ms=4,lw=1.7)
        axs[i].axvline(1,color='.35',ls=':',lw=.85)
        axs[i].set(xscale='log',xlabel='Multiplier on fitted $\\kappa$',ylabel='Decision disagreement (%)',title=w)
        axs[i].set_xticks(means.index,['0.25','0.5','1','2','4']);axs[i].minorticks_off()
    save(fig,'kappa_sensitivity')
