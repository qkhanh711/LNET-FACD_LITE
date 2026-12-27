"""Select beta without looking at held-out decisions. Compare screening rules."""
from plot import *
d=pd.read_csv(out/'ai.csv')
keys=['workload','method','seed','beta']
cal=d.query("split=='cal'");test=d.query("split=='test'")
rows=[]
for metric in ('predicted','agent_flip'):
    eligible=cal[(cal[metric]<=.05)&(cal.method=='FACD')]
    s=eligible.sort_values(['cost','beta']).drop_duplicates(keys[:-1])
    x=test.merge(s[keys+[metric]].rename(columns={metric:'screen'}),on=keys,validate='1:1')
    assert len(x)==10
    rows.append(x.assign(selection=metric,violation=x.agent_flip>.05))
t=pd.concat(rows)
t.to_csv(out/'selection.csv',index=False)
r=t.groupby(['workload','selection'])[['cost','agent_flip','flip','task_error','violation']].mean()
r.to_csv(out/'selection_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.95),layout='constrained')
for ax,w in zip(axs,['Air','Bike']):
    a=t[t.workload==w].pivot(index='seed',columns='selection',values='agent_flip')
    xx=np.array([0,1])
    for k,(_,row) in enumerate(a.iterrows()):
        ax.plot(xx+.02*(k-2),row[['predicted','agent_flip']].values*100,'o-',ms=4,color=colors[0],alpha=.55,lw=.9)
    ax.axhline(5,color=colors[1],ls='--',lw=1)
    ax.set_xticks(xx,['Model risk','Calibration replay'])
    ax.set(xlim=(-.26,1.26),ylim=(0,max(12,110*a.values.max())),title={'Air':'Air quality','Bike':'Bike demand'}[w],xlabel='Setting selected using')
    ax.set_ylabel('Test agent disagreement (%)')
save(fig,'risk_target')
