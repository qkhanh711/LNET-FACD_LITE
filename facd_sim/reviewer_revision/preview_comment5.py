"""R1.5 figure-layout preview using only completed experiment data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'0_revision/experiments/reviewer_validation'
DEST=ROOT/'0_revision/comment5_figures';DEST.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    fig.tight_layout();fig.savefig(DEST/(name+'.png'),dpi=170,bbox_inches='tight');fig.savefig(DEST/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def app():
    curves=pd.read_csv(OUT/'application_curves.csv');rates=pd.read_csv(OUT/'application_rates.csv');fits=pd.read_csv(OUT/'application_fits.csv')
    c=curves[(curves.channel=='PT08.S1(CO)')&(curves.agent==0)]
    r=rates[(rates.channel=='PT08.S1(CO)')&(rates.agent=='CO(GT)')&(rates.split=='test')]
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    ax=axs[0,0]
    ax.plot(c.lag,c.test_flip,'o-',label='Held-out measured decision changes',color='#286b9b')
    ax.plot(c.lag,c.exponential,'--',label='Exponential fit (calibration only)',color='#bd6b2c')
    ax.plot(c.lag,c.saturating,':',label='Saturating alternative',color='#36826c')
    ax.set(title='(a) Does the assumed risk curve fit?',xlabel='Version lag (hourly updates)',ylabel='Decision-change probability');ax.legend(fontsize=8)
    ax=axs[0,1]
    values=[fits.test_curve_rmse,fits.monotone_curve_rmse,fits.saturating_curve_rmse,fits.zero_predictor_rmse]
    ax.boxplot(values,tick_labels=['Exponential','Monotone','Saturating','Zero-flip'],showfliers=True)
    ax.set(title='(b) Held-out fit across 32 agent/channel pairs',ylabel='Risk-curve RMSE');ax.tick_params(axis='x',labelsize=8)
    ax=axs[1,0]
    ax.plot(r.lag,r.flip_rate,'o-',label='Changed action vs fresh context')
    ax.plot(r.lag,r.task_error,'s-',label='Task error vs measured reference')
    ax.axhline(r.fresh_task_error.iloc[0],ls='--',color='gray',label='Fresh-context task error')
    ax.set(title='(c) Changed action and wrong action are distinct',xlabel='Version lag (hourly updates)',ylabel='Fraction of decisions');ax.legend(fontsize=8)
    ax=axs[1,1]
    for channel,label in [('PT08.S1(CO)','S1 context'),('PT08.S2(NMHC)','S2 context'),('T','Temperature context')]:
        g=curves[(curves.channel==channel)&(curves.agent==0)]
        ax.plot(g.lag,g.test_flip,'o-',label=label)
    ax.set(title='(d) Sensitivity depends on the context object',xlabel='Version lag (hourly updates)',ylabel='Held-out decision-change probability');ax.legend(fontsize=8)
    fig.suptitle('R1.5 — Application-layer validation (current measured-data results)',fontsize=13,y=1.02)
    save(fig,'comment5_application')

def network():
    df=pd.read_csv(OUT/'network_all_runs.csv');df=df[np.isclose(df.beta,.3)]
    methods=['facd','popularity','none'];labels={'facd':'FACD-Lite','popularity':'Popularity menu','none':'Direct only'}
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    cases=[('link_0p4',.4),('link_0p7',.7),('link_1p0',1.),('default',1.2)]
    for method in methods:
        y=[];err=[]
        for case,x in cases:
            a=1-df[(df.method==method)&(df.condition==case)].drop_fraction
            y.append(a.mean()*100);err.append(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))*100)
        axs[0,0].errorbar([x for case,x in cases],y,yerr=err,marker='o',capsize=3,label=labels[method])
    axs[0,0].set(title='(a) Link-capacity stress',xlabel='Link-capacity multiplier',ylabel='Served demand (%)',ylim=(45,104));axs[0,0].legend(fontsize=8)
    cases=[('store_0p5',.5),('store_0p8',.8),('default',1.2)]
    for method in methods:
        y=[];err=[]
        for case,x in cases:
            a=df[(df.method==method)&(df.condition==case)].drop_fraction
            y.append(a.mean()*100);err.append(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))*100)
        axs[0,1].errorbar([x for case,x in cases],y,yerr=err,marker='o',capsize=3,label=labels[method])
    axs[0,1].set(title='(b) Store-budget stress',xlabel='Store request-budget multiplier',ylabel='Dropped demand (%)');axs[0,1].legend(fontsize=8)
    cases=['default','bottleneck','link_0p7','store_0p5'];ax=axs[1,0];xx=np.arange(4)
    for j,(metric,label) in enumerate([('max_link_utilization','Max link'),('max_store_utilization','Max store'),('max_memory_utilization','Max memory')]):
        vals=[df[(df.method=='facd')&(df.condition==case)][metric].mean() for case in cases]
        ax.bar(xx+(j-1)*.24,vals,width=.23,label=label)
    ax.axhline(1,color='red',ls='--',lw=1);ax.set_xticks(xx,['Default','Bottleneck','Link 0.7','Store 0.5'],fontsize=8)
    ax.set(title='(c) Executed utilization and capacity limit',ylabel='Mean across seeds of per-run maximum',ylim=(0,1.14));ax.legend(fontsize=8,loc='lower left')
    d=pd.read_csv(OUT/'bottleneck_17_facd_b0.3_iterations.csv');ax=axs[1,1]
    ax.plot(d.iteration,d.trial_max_link_violation,'o-',ms=3,label='Before repair')
    ax.plot(d.iteration,d.max_capacity_violation,'s-',ms=3,label='After repair')
    ax.set(title='(d) Does repair actually restore feasibility?',xlabel='Controller iteration',ylabel='Max normalized positive link violation');ax.legend(fontsize=8)
    fig.suptitle('R1.5 — Network validation (fixed beta = 0.3, five seeds)',fontsize=13,y=1.02)
    save(fig,'comment5_network')

if __name__=='__main__':app();network()
