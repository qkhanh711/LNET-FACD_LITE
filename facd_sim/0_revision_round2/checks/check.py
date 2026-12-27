from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'experiments'))
from network import make,Layout,seeds,out,root
import numpy as np,pandas as pd
from scipy.stats import t
def fieller(f,b,k=1):
    x,y=f.mean(),b.mean()
    q=t.ppf(1-.025/k,len(b)-1)**2
    v,c,_,w=(np.cov(f,b)/len(b)).ravel()
    A=y*y-q*w;D=x*y-q*c;C=x*x-q*v
    assert A>0 and D*D>=A*C
    return 100*(1-(D+np.array([1,-1])*np.sqrt(D*D-A*C))/A)
folder=root/'round2_fig3'
raw=pd.read_csv(folder/'all_runs.csv')
sc=pd.read_csv(folder/'scaling.csv')
seed_ids=sorted(raw.seed.unique())
assert len(seed_ids)==20
weights=np.random.default_rng(20261227).multinomial(20,[.05]*20,50000)/20
rows=[];pairs=[]
for r in sc.itertuples():
    d=raw[(raw.N==r.N)&(raw.alpha==r.alpha)&raw.method.isin(['facd','lfu_ttl','popularity','age_only_wf','lfu_periodic'])]
    def pivot(field):
        return d.pivot(index='seed',columns=['method','parameter','xi'],values=field).loc[seed_ids]
    c=pivot('cost');risk=pivot('risk')
    assert c.notna().all().all() and risk.notna().all().all()
    f=c['facd',r.parameter_facd,r.xi_facd].values
    b=c[r.method_best,r.parameter_best,r.xi_best].values
    assert np.isclose(100*(1-f.mean()/b.mean()),r.saving,atol=1e-10)
    for s,fc,bc in zip(seed_ids,f,b):pairs.append([r.N,r.alpha,s,fc,bc])
    mask=c.columns.get_level_values(0)=='facd'
    test=np.where(weights@risk.values<=.05,weights@c.values,np.inf)
    fb=test[:,mask].min(1);bb=test[:,~mask].min(1)
    assert np.isfinite(fb+bb).all()
    boot=100*(1-fb/bb)
    rows.append([r.N,r.alpha,r.saving,*fieller(f,b),*fieller(f,b,21),*np.percentile(boot,[2.5,97.5,2.5/21,100-2.5/21]),(f<b).sum()])
res=pd.DataFrame(rows,columns='N alpha saving lo95 hi95 lo_family hi_family lo_retune hi_retune lo_retune_family hi_retune_family wins'.split())
res.to_csv(here/'intervals.csv',index=False)
pd.DataFrame(pairs,columns='N alpha seed facd best'.split()).to_csv(here/'paired_costs.csv',index=False)
print(res.round(3).to_string(index=False))
fixed=pd.read_csv(out/'fixed.csv')
rows=[];objects=[]
def minimum_drop(q,cap):
    # Maximum unweighted traffic admitted by an unsplit direct-only source, ignoring links.
    vals=np.array([0.])
    for x in q:vals=np.r_[vals,vals[vals+x<=cap+1e-10]+x]
    return q.sum()-vals.max()
for cond in ['source05','source08']:
 for s in seeds:
    I=make(cond,s);o=I.pair_o;Q=I.q.sum()
    by=lambda weights:np.bincount(o,weights,minlength=I.objects)
    q=by(I.q);active=q>0
    floor=np.array([minimum_drop(I.q[o==j],I.store[j]) for j in range(I.objects)])
    for m,p in [('facd','0.3'),('ttl','1'),('periodic','1'),('nodag','0.3')]:
        a=np.load(out/f'bounded/network/{cond}_{s}_{m}_{p}.npz')
        menu=a['menu'];z=a['z'];L=Layout(I,menu);u=L.unpack_u(z)
        copies=menu.sum(0);cached=copies>0;D=z[L.drop_start:]
        drop=by(D*I.q)
        used=(z[:L.nx]>.5)&(L.relay<0)
        direct=np.bincount(o[L.pair[used]],I.q[L.pair[used]],minlength=I.objects);relay=q-direct-drop
        assert max(direct+u.sum(0)-I.store)<1e-6 and max(abs(relay[~cached]),default=0)<1e-7
        assert min((drop-floor)[~cached],default=0)>-1e-7
        r=fixed.query('condition==@cond and seed==@s and method==@m').iloc[0]
        assert abs(drop.sum()/Q-r['drop'])<1e-8
        pct=lambda v:100*v.sum()/Q
        rows.append([cond,s,m,cached.sum(),copies.sum(),(copies>1).sum(),pct(q[cached]),pct(floor[~cached]),pct(drop[~cached]),pct(drop[cached]),pct(drop),100*r.weighted_drop,pct(direct),pct(relay),pct(u),100*r.served_risk,r.cost])
        for j in np.where(active)[0]:objects.append([cond,s,m,j,copies[j],q[j],I.store[j],direct[j],relay[j],u[:,j].sum(),drop[j],floor[j] if not cached[j] else 0,100*drop[j]/Q])
a=pd.DataFrame(rows,columns='condition seed method distinct slots replicated coverage floor uncovered_drop covered_drop drop weighted_drop direct relay refresh served_risk cost'.split())
a.to_csv(here/'source_seeds.csv',index=False)
a.groupby(['condition','method']).mean().drop(columns='seed').to_csv(here/'source_summary.csv')
pd.DataFrame(objects,columns='condition seed method object copies demand quota direct relay refresh dropped min_forced_drop drop_pp'.split()).to_csv(here/'source_objects.csv',index=False)
print(a.query('condition=="source05" and method in ["facd","ttl"]').round(3).to_string(index=False))
print(a.groupby(['condition','method']).mean().round(3).to_string())
obj=pd.read_csv(here/'source_objects.csv')
m=obj[obj.method=='facd'].merge(obj[obj.method=='ttl'],on=['condition','seed','object'],suffixes=('_f','_l'),validate='one_to_one')
m['group']=np.select([(m.copies_f>0)&(m.copies_l>0),m.copies_f>0,m.copies_l>0],['both','FACD only','LFU only'],default='neither')
m['demand_pp']=100*m.demand_f/m.groupby(['condition','seed']).demand_f.transform('sum')
joint=m.groupby(['condition','group'])[['demand_pp','drop_pp_f','drop_pp_l']].sum()/5
print(joint);joint.to_csv(here/'coverage_overlap.csv')
g=a[a.method=='facd'].merge(a[a.method=='ttl'],on=['condition','seed'],suffixes=('_f','_l'))
g['gap']=g.drop_f-g.drop_l;g['gap_lower']=g.floor_f-g.drop_l
for c,h in g.groupby('condition'):
    d=h.gap
    print(c,'gap',d.mean(),t.ppf(.975,4)*d.sem(),'lower limit vs observed LFU',h.gap_lower.mean(),h.gap_lower.min())
    print('coverage-only bound', ((100-h.coverage_f)*(1-float(c[-2:])/10)).mean())
g.to_csv(here/'source_gap.csv',index=False)
r=pd.read_csv(out/'routed_runs.csv')
print(r.query("condition=='source05' and method=='facd'").groupby('param')[['drop','risk','served_risk','cost']].mean())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(9,3.45),sharey=True,layout='constrained')
for ax,lo,hi,title in zip(axs,['lo95','lo_family'],['hi95','hi_family'],['Pointwise 95% intervals','95% family coverage (Bonferroni)']):
    ax.axhline(0,color='0.2',lw=.8)
    ax.grid(axis='y',alpha=.24)
    for j,(alpha,z) in enumerate(res.groupby('alpha')):
        ax.errorbar(np.arange(7)+.20*(j-1),z.saving,yerr=[z.saving-z[lo],z[hi]-z.saving],label=f'α = {alpha:.1f}',fmt=['o','s','^'][j],ms=4,capsize=2,lw=1.15)
    ax.set_xticks(range(7),sorted(res.N.unique()))
    ax.set(xlabel='Agents',title=title)
axs[0].set_ylabel('Traffic saving vs. LFU-TTL (%)')
axs[0].legend(fontsize=8)
fig.savefig(here/'R1b_intervals.pdf')
fig.savefig(here/'R1b_intervals.png',dpi=230)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8.5,3.3),layout='constrained')
for ax,metric,title in zip(axs,['coverage','drop'],['Demand covered by a relay (%)','Demand dropped (%)']):
    for j,(m,label) in enumerate([('facd','FACD-Lite'),('ttl','LFU-TTL')]):
        d=a[(a.condition=='source05')&(a.method==m)]
        xx=np.arange(5)+(j-.5)*.36
        ax.bar(xx,d[metric],width=.34,label=label,color=['#2f6f9f','#e69532'][j])
        if metric=='drop':ax.scatter(xx,d.floor,color='black',marker='_',s=125,lw=1.7,label='Fixed-menu lower bound' if j==0 else None)
    ax.set_xticks(range(5),seeds);ax.set(xlabel='Seed',title=title,ylim=(0,110 if metric=='coverage' else 46))
    if metric=='coverage':ax.legend(ncol=2,fontsize=8,loc='upper center')
    else:ax.legend(handles=[ax.collections[0]],loc='upper left',fontsize=8)
fig.savefig(here/'source05.pdf')
fig.savefig(here/'source05.png',dpi=230)
