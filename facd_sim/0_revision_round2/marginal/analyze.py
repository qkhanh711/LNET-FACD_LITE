from trial import *
from results import audit,inst
from scipy.stats import t
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(f,variant):
    r=audit(f,24)
    I=inst(24,r['condition'],r['seed'])
    with np.load(f.with_suffix('.npz')) as a:
        menu,z=a['menu'],a['z']
    L=Layout(I,menu);u=L.unpack_u(z)
    k=(z[:L.nx]>.5)&(L.relay>=0)
    i=L.pair[k];o=I.pair_o[i];rr=L.relay[k]
    r['method']=variant
    r['coverage']=I.q[menu.any(axis=0)[I.pair_o]].sum()/I.q.sum()
    r['objects']=menu.any(axis=0).sum();r['copies']=menu.sum()
    r['service']=1-r['drop']
    r['no_refresh']=I.q[i][u[rr,o]<=1e-10].sum()/I.q.sum()
    r['positive_service']=r['service']-r['no_refresh']
    r['weighted_fresh']=1-r['weighted_drop']-r['risk']
    r['traffic_per_served']=r['cost']/r['service']
    r['refresh']=u.sum()/I.q.sum()
    assert abs(r['served_risk']-r['risk']/(1-r['weighted_drop']))<1e-7
    return r
rows=[]
for c in ['default','bottleneck','source05','source08']:
    for s in seeds:
        prev=(out/'bounded' if c in bounded.hard else out)/'network'
        for b in (network.betas if c in bounded.hard else [.3]):
            for mode in ['facd','marginal']+(['quota'] if c in bounded.hard else []):
                f=(prev if mode=='facd' else here/'network')/f'{c}_{s}_{mode}_{b}.csv'
                if f.exists():rows.append(read(f,mode))
        rows.append(read(prev/f'{c}_{s}_ttl_1.csv','ttl'))
d=pd.DataFrame(rows)
cols=['service','coverage','served_risk','no_refresh','positive_service','weighted_drop','weighted_fresh','cost','traffic_per_served','objects','copies','refresh']
for col in cols[:7]:d[col]*=100
d.to_csv(here/'results.csv',index=False)
summary=d.groupby(['condition','method','param'])[cols].mean()
summary['n']=d.groupby(['condition','method','param']).size()
summary.to_csv(here/'summary.csv')
fixed=d[(d.param==.3)|(d.method=='ttl')]
print(fixed.groupby(['condition','method'])[cols[:10]].mean().round(3).to_string())
print('files',len(d),'max audit error',d.audit_error.max())
if len(d)!=160:sys.exit(1)
pairs=[]
for (c,b),g in d[d.method!='ttl'].groupby(['condition','param']):
    old=g[g.method=='facd'].set_index('seed')
    for m in ['marginal','quota']:
        a=g[g.method==m].set_index('seed')
        if a.empty:continue
        assert sorted(a.index)==sorted(old.index)==sorted(seeds)
        for col in cols:
            diff=a[col]-old[col];delta=diff.mean();h=diff.sem()*t.ppf(.975,4)
            pairs.append([c,b,m,col,delta,delta-h,delta+h,(diff>1e-9).sum()])
pd.DataFrame(pairs,columns=['condition','beta','method','metric','change','lo95','hi95','increases']).to_csv(here/'paired.csv',index=False)
stats=pd.concat([pd.read_csv(f).assign(job=f.stem) for f in here.glob('*_stats.csv')])
print(stats.groupby(['stage','status']).gap_abs.agg(['size','max']),stats.fallback.sum())
plt.rcParams.update({'font.family':'DejaVu Serif','axes.spines.top':False,'axes.spines.right':False,'font.size':9,'pdf.fonttype':42})
fig,axes=plt.subplots(2,3,figsize=(9.7,5.2))
fig.subplots_adjust(left=.095,right=.98,bottom=.105,top=.82,wspace=.35,hspace=.34)
labels=['FACD-Lite','Marginal','Marginal + quota','LFU-TTL']
colors=['#2f6f9f','#168067','#c65c1f','#777777']
for i,c in enumerate(['source05','source08']):
    for j,col in enumerate(['service','served_risk','cost']):
        ax=axes[i,j]
        a=fixed[fixed.condition==c].pivot(index='seed',columns='method',values=col)[['facd','marginal','quota','ttl']]
        ax.plot(np.arange(4),a.values.T,color='#b5bdc4',lw=.65,alpha=.72,zorder=1)
        for x,y in enumerate(a.mean()):
            ax.scatter(x,y,color=colors[x],s=34,zorder=3)
            ax.annotate(f'{y:.2f}' if j<2 else f'{y:.3f}',(x,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8,color=colors[x],weight='bold')
        ax.set_xticks(range(4),['Base','MG','MG+Q','LFU'])
        ax.set_xlim(-.4,3.4);ax.margins(y=.23)
        ax.grid(axis='y',alpha=.25)
        if i==0:ax.set_title(['Demand served (%)','Risk on served demand (%)','Normalized traffic cost'][j])
        if j==0:ax.set_ylabel('Source factor '+['0.5','0.8'][i])
fig.legend([Line2D([],[],marker='o',color=x,ls='') for x in colors],labels,loc='upper center',ncol=4,frameon=False)
fig.text(.5,.015,'Gray lines connect paired seeds. Colored markers show five-seed means.',ha='center')
for ext in ['pdf','png']:fig.savefig(here/('comparison.'+ext),dpi=250)
