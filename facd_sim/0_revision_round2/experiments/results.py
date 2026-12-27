from bounded import hard
from network import make,conditions,betas
from plot import *
from functools import lru_cache
import json
names=dict(facd='FACD-Lite',nodag='NoDAG',popularity='Popularity',none='Direct',ttl='LFU-TTL',periodic='LFU-Periodic')
@lru_cache(None)
def inst(n,c,s):
    return make_instance(seed=int(s),agents=n,**dict({'capacity_factor':1.2},**conditions[c]))
def audit(f,n):
    r=pd.read_csv(f).iloc[0].to_dict()
    I=inst(n,r['condition'],r['seed'])
    with np.load(f.with_suffix('.npz')) as pack:
        menu=pack['menu'];z=pack['z']
    L=Layout(I,menu)
    x=z[:L.nx];drop=z[L.drop_start:]
    assert np.max(abs(np.r_[x,drop]-np.round(np.r_[x,drop])))<1e-7
    assert np.all((z>=-1e-8)&(z<=1+1e-8))
    assert np.allclose(np.bincount(L.pair,x,minlength=I.pairs)+drop,1,rtol=0,atol=1e-8)
    u=L.unpack_u(z)
    load=np.zeros(len(I.edges));src=u.sum(0).copy()
    oo=I.pair_o;demand=np.zeros_like(u)
    for i,k in zip(L.pair[x>.5],L.relay[x>.5]):
        j=oo[i]
        if k<0:
            src[j]+=I.q[i];route=I.fresh_paths[i]
        else:
            demand[k,j]+=I.q[i];route=I.relay_paths[k][i]
        load[route]+=I.q[i]*I.sizes[j]
    for k,j in L.ro:
        load[I.refresh_paths[k][j]]+=u[k,j]*I.sizes[j]
    h=(L.relay>=0)&(x>.5);i=L.pair[h];k=L.relay[h];j=oo[i]
    g=I.gamma[i];rate=u[k,j]
    if r['method'] in ('periodic','ttl'):
        age=1/np.maximum(rate,1e-30)
        if r['method']=='ttl':age=np.maximum(0,age-1/demand[k,j])
        v=g*age
        risk=1+np.expm1(-v)/np.maximum(v,1e-20)
        if r['method']=='ttl':risk*=1-1/(1+demand[k,j]*age)
    else:risk=g/(g+rate)
    check=dict(link=max(load/I.capacity),source=max(src/np.maximum(I.store,1e-12)),memory=max(menu@I.sizes/I.memory),cost=load.sum()/I.B0,drop=drop@I.q/I.q.sum(),weighted_drop=drop@(I.psi*I.q)/I.D,risk=(I.psi[i]*I.q[i])@risk/I.D)
    assert max(check[k] for k in ['link','source','memory'])<=1+1e-6
    err=max(abs(v-r[k]) for k,v in check.items())
    assert err<1e-7,(str(f),err)
    return dict(N=n,**r,audit_error=err,protocol='bounded' if r['condition'] in hard else 'standard')
def collect():
    rows=[]
    for n in [12,24,48]:
        for c in (conditions if n==24 else ['default','bottleneck']):
            folder=out/f'n{n}' if n!=24 else (out/'bounded' if c in hard else out)
            files=sorted((folder/'network').glob(c+'_*.csv'))
            assert len(files)==(155 if n==24 else 30),(n,c,len(files))
            rows.extend(audit(f,n) for f in files)
    d=pd.DataFrame(rows)
    assert not d.duplicated(['N','condition','seed','method','param']).any()
    d.to_csv(out/'routed_runs.csv',index=False)
    stats=[]
    for f in (out/'bounded').glob('*.csv'):
        a=pd.read_csv(f);a['job']=f.stem
        stats.append(a)
    allstats=pd.concat(stats)
    allstats.to_csv(out/'solver_stats.csv',index=False)
    print(allstats.groupby(['stage','status']).gap_abs.agg(['size','mean','max']))
    print('fallback',allstats.fallback.sum(),'audit',d.audit_error.max())
    return d
def summarize(d):
    d['service']=100*(1-d['drop'])
    d['hit']=(d['drop']<1e-7)&(d.risk<=.05)
    d['peak']=d[['link','source','memory']].max(axis=1)
    # Keep a fixed policy setting per method, not per-test tuning.
    fixed=d[d.param==np.where(d.method.isin(['ttl','periodic']),1,.3)]
    assert len(fixed)==390
    fixed.to_csv(out/'fixed.csv',index=False)
    k=['N','condition','method']
    g=fixed.groupby(k)
    summary=g[['service','served_risk','cost','peak','link','source','memory']].mean()
    summary['hits']=g.hit.sum()
    for col in ['service','served_risk','cost']:summary[col+'_ci']=2.77645*g[col].sem()
    summary.to_csv(out/'routed_summary.csv')
    hits=d.query('N==24').groupby(['condition','method','seed']).hit.any().groupby(level=[0,1]).sum().unstack()
    hits.to_csv(out/'grid_hits.csv')
    print(hits);print(summary.loc[24].service.unstack().round(2))
    cs=['default','memory15','memory05','bottleneck','link1','link07','link04','source08','source05']
    labels=['Reference','Mem. 15%','Mem. 5%','Bottleneck','Link 1.0','Link 0.7','Link 0.4*','Src. 0.8*','Src. 0.5*']
    fig,axes=plt.subplots(2,2,figsize=(9.2,5.25),layout='constrained')
    for ax,col,title,factor in zip(axes.flat,['service','served_risk','cost','link'],['Demand served (%)','Risk on served demand (%)','Normalized traffic cost','Peak link utilization (%)'],[1,100,1,100]):
        for j,(m,name) in enumerate(names.items()):
            a=summary.loc[24].xs(m,level='method').loc[cs]
            ax.scatter(np.arange(len(cs))+(j-2.5)*.115,a[col]*factor,marker='os^DvX'[j],s=20,color=colors[j],label=name)
        ax.set_xticks(range(len(cs)),labels,rotation=36,ha='right',fontsize=8)
        ax.axvspan(5.5,8.5,color='0.9',alpha=.45,zorder=-1)
        ax.set_ylabel(title)
    for ax in axes[0]:ax.tick_params(labelbottom=False)
    axes[0,0].legend(loc='lower left',fontsize=7,ncol=2,columnspacing=.4,handletextpad=.2)
    save(fig,'routed_constraints')
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.8),layout='constrained')
    for ax,col,title in zip(axes,['service','cost'],['Demand served (%)','Normalized traffic cost']):
        for j,(m,name) in enumerate(names.items()):
            a=summary.xs(('bottleneck',m),level=('condition','method'))
            ax.plot(a.index,a[col],marker='os^DvX'[j],ls=['-','--',':','-.','--',':'][j],label=name,lw=1.3,ms=4,color=colors[j])
        ax.set_xticks([12,24,48]);ax.set(xlabel='Agents',ylabel=title)
    axes[0].legend(fontsize=7,ncol=2,columnspacing=.4)
    save(fig,'routed_size')
def target():
    ai=pd.read_csv(out/'ai.csv')
    test=ai[ai.split=='test']
    t=test[(test.predicted<=.05)&test.predicted.notna()].sort_values(['cost','beta']).drop_duplicates(['workload','method','seed']).copy()
    t['violation']=t.agent_flip>.05
    t.to_csv(out/'target_check.csv',index=False)
    print(t.groupby(['workload','method'])[['predicted','agent_flip','flip','violation']].mean())
    test=pd.concat([test,pd.read_csv(out/"sensitivity.csv").query("split=='test' and method!='factor_1'")])
    for f in (out/"ai_raw").glob("*.npz"):
        name,seed,tail=f.stem.split('_',2)
        method,b=tail.rsplit('_',1)
        with np.load(f) as z,np.load(out/(name+'_data.npz')) as v:
            row=test[(test.workload==name)&(test.seed==int(seed))&(test.method==method)&np.isclose(test.beta,float(b))].iloc[0]
            assert abs((v['fresh'][v['ids'],-1]!=z['final']).mean()-row.flip)<1e-9
            assert abs((v['truth'][v['ids'],-1]!=z['final']).mean()-row.task_error)<1e-9
            assert abs((v['fresh'][v['ids'],:-1]!=z['action']).mean()-row.agent_flip)<1e-9
if __name__=='__main__':
    target();summarize(collect())
