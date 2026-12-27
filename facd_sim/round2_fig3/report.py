from run import out,root,jobs,cfg
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hashlib,json
data=[]
for mode in ['base','corrected']:
    for n,a,s in jobs:
        frame=pd.read_csv(out/'raw'/f'{mode}_{n}_{a}_{s}.csv')
        assert len(frame)==(30 if mode=='base' or (n,a)!=(200,.8) else 196)
        assert (frame.N==n).all() and (frame.alpha==a).all() and (frame.seed==s).all()
        data.append(frame)
df=pd.concat(data,ignore_index=True)
key=['N','alpha','method','parameter','xi']
assert not df.duplicated(key+['seed']).any()
assert df.risk.between(0,1).all() and np.isfinite(df.cost).all() and (df.cost>0).all()
df.to_csv(out/'all_runs.csv',index=False)
agg=df.groupby(key).agg(cost=('cost','mean'),risk=('risk','mean'),ci95=('cost',lambda x:1.96*x.sem()),seeds=('seed','size')).reset_index()
assert (agg.seeds==20).all()
agg.to_csv(out/'aggregate.csv',index=False)
pick=agg[agg.risk<=.05].sort_values(['cost','risk']).drop_duplicates(key[:3]).sort_values(key[:3])
pick.to_csv(out/'selected.csv',index=False)
facd=pick.query("method=='facd'")
base=pick[pick.method.isin(['lfu_ttl','lfu_periodic','age_only_wf','popularity'])].sort_values('cost').drop_duplicates(['N','alpha'])
sc=facd.merge(base,on=['N','alpha'],suffixes=('_facd','_best'))
assert len(sc)==21
sc['saving']=100*(1-sc.cost_facd/sc.cost_best)
sc.to_csv(out/'scaling.csv',index=False)
names={'facd':'FACD-Lite','nodag':'NoDAG','NoWF':'NoWF','Static':'Static-$u$','popularity':'PopMenu-WF','random':'RandomMenu','NoRelay':'NoRelay'}
ab=pick.query('N==200 and alpha==0.8').set_index('method').loc[list(names)]
ab.to_csv(out/'ablation.csv')
print(ab,sc[['N','alpha','method_best','saving']],sep='\n')
old=pd.read_csv(root/'0_revision/experiments/new_r2c2_main/all_runs.csv')
check=df.query("N==200 and alpha==0.8 and method=='facd'").merge(old,left_on=['seed','parameter'],right_on=['seed','beta'],validate='1:1')
assert len(check)==300
check['delta_cost']=check.cost-check.bytes_norm
check['delta_risk']=check.risk-check.error
check['delta_obj']=check.delta_risk+check.parameter*check.delta_cost
audit=check[['seed','parameter','delta_cost','delta_risk','delta_obj']]
audit.to_csv(out/'reference_check.csv',index=False)
print(audit.describe())
print(audit[audit.parameter==ab.loc['facd','parameter']].describe())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'dejavuserif'})
def render(ax,panel):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe1e5',lw=.6)
    ax.tick_params(length=3)
    if panel==0:
        ax.bar(range(7),ab.cost,yerr=ab.ci95,color=['#2f6f9f','#76b7b2','#ff9da7','#9c755f','#edc948','#bab0ac','#4e4e4e'],edgecolor='#000000',linewidth=.65,capsize=2.2,error_kw={'elinewidth':.95})
        ax.set_xticks(range(7),names.values(),rotation=38,ha='right',rotation_mode='anchor')
        ax.set_ylabel('Normalized traffic cost')
        ax.set_ylim(.70,1.025)
        ax.set_yticks(np.arange(.70,1.01,.05))
    else:
        for (alpha,d),color,marker,style in zip(sc.groupby('alpha'),['#1f77b4','#ff7f0e','#2ca02c'],['o','s','^'],['-','--','-.']):
            ax.plot(d.N,d.saving,style,marker=marker,color=color,mfc=color,ms=4,lw=1.4,label=rf'$\alpha={alpha:.1f}$')
        ax.axhline(0,color='#333333',lw=.75)
        ax.set_xscale('log')
        ticks=sorted(sc.N.unique())
        ax.set_xticks(ticks,ticks,rotation=40,ha='right')
        ax.minorticks_off()
        ax.set_ylabel('Traffic cost saving (%)')
        ax.set_xlabel('Number of agents, $N$')
        ax.legend(loc='best',frameon=True,fontsize=8,handlelength=1.9)
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(out/(name+'.'+ext),dpi=400,facecolor='white')
    plt.close(fig)
for k,name in enumerate(['facd_exp3_component_ablation','facd_exp4_scaling_savings']):
    fig,ax=plt.subplots(figsize=(3.65,2.85))
    fig.subplots_adjust(left=.18,right=.965,top=.96,bottom=.34)
    render(ax,k)
    save(fig,name)
fig,axes=plt.subplots(1,2,figsize=(7.4,3.12))
fig.subplots_adjust(left=.085,right=.98,top=.955,bottom=.385,wspace=.30)
for k,ax in enumerate(axes):
    render(ax,k)
    fig.text(ax.get_position().x0+ax.get_position().width/2,.025,['(a) Component ablation','(b) Scalability'][k],ha='center',fontsize=10)
save(fig,'Fig3_corrected')
files=[*out.glob('*.py'),out/'refresh.cpp',root/'config.yml',*[root/(x+'.py') for x in ['workload','policies','metrics','reviewer_single_service_v1/solver','reviewer_revision/model','reviewer_revision/main_euclidean_frontier']]]
(out/'manifest.json').write_text(json.dumps(dict(config=cfg,runs=len(df),sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}),indent=2))
