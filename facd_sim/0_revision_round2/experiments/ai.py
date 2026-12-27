from common import *
from reviewer_revision.model import Instance
from reviewer_revision.main_euclidean_frontier import ProxyPath
from scipy.optimize import least_squares,minimize_scalar
import zipfile
from concurrent.futures import ProcessPoolExecutor
def prepare(name):
    if name=='Air':
        d=pd.read_csv(root/'reviewer_revision/data/AirQualityUCI.csv',sep=';',decimal=',').dropna(subset=['Date','Time']).replace(-200,np.nan)
        index=pd.to_datetime(d.Date+' '+d.Time,format='%d/%m/%Y %H.%M.%S')
        x=d.iloc[:,[3,6,8,10,11,12,13,14]].values
        y=d[['CO(GT)','NO2(GT)','C6H6(GT)']].shift(-1).values
        assert (index.diff().dropna()==pd.Timedelta(hours=1)).all()
    else:
        with zipfile.ZipFile(out/'bike.zip') as z:d=pd.read_csv(z.open('hour.csv'))
        d.index=pd.to_datetime(d.dteday)+pd.to_timedelta(d.hr,unit='h')
        d=d.asfreq('h')
        d['sine']=np.sin(d.hr*np.pi/12);d['cosine']=np.cos(d.hr*np.pi/12)
        x=d[['casual','registered','temp','hum','windspeed','workingday','sine','cosine']].values
        y=d[['casual','registered']].shift(-1).values
    n=len(x);A=y.shape[1];O=x.shape[1]
    b=n//2;c=3*n//4
    valid=np.isfinite(x).all(1)&np.isfinite(y).all(1)
    train=valid&(np.arange(n)<b-1)
    x=(x-x[train].mean(0))/x[train].std(0)
    design=np.c_[np.ones(n),x]
    co=np.linalg.solve(design[train].T@design[train]+np.diag([0]+[.01]*O),design[train].T@y[train])
    threshold=np.quantile(y[train],.75,axis=0)
    total=np.quantile(y[train].sum(1),.75)
    def actions(pred):
        a=pred>=threshold
        final=a.any(1) if name=='Air' else pred.sum(1)>=total
        return np.c_[a,final]
    fresh=actions(design@co);truth=actions(y)
    # Matched test timestamps with complete hourly history for all features.
    hist=pd.Series(np.isfinite(x).all(1)).rolling(49).min().values==1
    ids=np.flatnonzero(valid&hist&(np.arange(n)>=c+72))
    cal=np.flatnonzero(valid&hist&(np.arange(n)>=b+72)&(np.arange(n)<c-1))
    assert len(ids)>500 and len(cal)>500
    lags=np.array([0,1,2,4,8,12,24,48])
    rows=[]
    for j in range(O):
        def curves(ix):
            return np.array([(actions(design[ix]@co+(x[ix-v,j]-x[ix,j])[:,None]*co[j+1])!=fresh[ix]).mean(0) for v in lags])
        z=curves(cal);test=curves(ids)
        for i in range(A):
            r=z[:,i]
            def unit(k):return 1-np.exp(-k*lags)
            def loss(k):return ((unit(k)-r)**2).mean()
            k=minimize_scalar(loss,bounds=(0,5),method='bounded').x if r.max()>0 else 0
            amp,ks=least_squares(lambda p:p[0]*unit(p[1])-r,[max(.01,r.max()),.1],bounds=([0,0],[1,5])).x
            rows.append(dict(agent=i,channel=j,k=k,amp=amp,ks=ks,rmse_unit=np.sqrt(((unit(k)-test[:,i])**2).mean()),rmse_sat=np.sqrt(((amp*unit(ks)-test[:,i])**2).mean())))
    params=pd.DataFrame(rows).sort_values(['agent','channel'])
    params.to_csv(out/f'{name}_fits.csv',index=False)
    print(name,'train/cal/test',train.sum(),len(cal),len(ids),'fresh_err',np.mean(fresh[ids,-1]!=truth[ids,-1]),flush=True)
    np.savez_compressed(out/f'{name}_data.npz',cal=cal,ids=ids,x=x,y=y,co=co,threshold=threshold,total=total,truth=truth,fresh=fresh)
def run(job):
    name,seed,method=job
    d=dict(np.load(out/f'{name}_data.npz'))
    ids,x,y,co,threshold,total,truth,fresh=[d[k] for k in ['ids','x','y','co','threshold','total','truth','fresh']]
    A=y.shape[1];O=x.shape[1];R=2
    params=pd.read_csv(out/f'{name}_fits.csv')
    a,o=np.indices((A,O)).reshape(2,-1)
    q=np.full(len(a),1.)
    amp=params.amp.values if method=='Calibrated' else np.ones(len(a))
    k=params.ks.values if method=='Calibrated' else params.k.values
    if method.startswith('factor_'):k=k*float(method.split('_')[1])
    # Unit update rate, equal-size contexts, one read/hour per agent/channel.
    rng=np.random.default_rng(seed)
    costs=rng.uniform(4,6,(A,O))
    local=rng.uniform(.5,1.5,(R,A))
    upload=rng.uniform(2,3,(R,O))
    I=Instance(seed,A,O,R,a,o,q,amp,1-np.exp(-k),np.ones(O),np.ones(O),np.full((R,O),10.),np.full(R,5.),np.full(O,A*1.2),[],np.empty(0),[ProxyPath(h) for h in costs.ravel()],[[ProxyPath(h) for h in row[a]] for row in local],[[ProxyPath(h) for h in row] for row in upload],costs.sum(),float(len(q)),{})
    rows=[]
    # Each stored object is initialized once, before the calibration window.
    start=d['cal'][0]-48
    data=pd.DataFrame(x).ffill().values
    t=np.arange(len(x)-start)[:,None,None]
    uniform=np.random.default_rng(7000+seed).random((len(t),R,O))
    grid=[.0001,.001,.003,.01,.03,.1,.3,1.,3.,10.]
    if method=='TTL':grid=[1,2,4,8,16,24,48]
    for b in grid:
        if method=='TTL':
            # LFU ties by channel id. Cache once per relay; read the nearest cached copy.
            dest=np.full(len(a),-1);dest[o<5]=local.argmin(0)[a[o<5]]
            u=np.zeros((R,O));is_hit=dest>=0
            u[dest[is_hit],o[is_hit]]=1/b
            cost=(costs.ravel()[~is_hit].sum()+local[dest[is_hit],a[is_hit]].sum()+(u*upload).sum())/costs.sum()
            pred_risk=np.nan
            ages=np.broadcast_to(t%b,(len(t),R,O))
        else:
            L,z,m,_=S.solve(I,beta=b,menu_kind='popularity' if method=='Popularity' else 'facd',iterations=30)
            assert m['drop_fraction']==0 and m['max_store_violation']<1e-6 and m['max_memory_violation']<1e-6
            dest=np.full(len(a),-1)
            mask=z[:L.nx]>.5;dest[L.pair[mask]]=L.relay[mask]
            u=L.unpack_u(z)
            cost=m['bytes_norm'];pred_risk=m['error']
            # Poisson refresh. An hourly sample is current at the left endpoint of its hour.
            hits=uniform<(-np.expm1(-u))
            ages=t-np.maximum.accumulate(np.where(hits,t,0),axis=0)
        for split,ix in [('cal',d['cal']),('test',ids)]:
            lag=ages[ix-start][:,dest,o].copy()
            lag[:,dest<0]=0
            stale=data[ix[:,None]-lag,o].reshape(len(ix),A,O)
            assert np.isfinite(stale).all()
            pred=co[0]+np.einsum('tao,oa->ta',stale,co[1:])
            action=pred>=threshold
            final=action.any(1) if name=='Air' else pred.sum(1)>=total
            rows.append(dict(workload=name,seed=seed,method=method,split=split,beta=b,cost=cost,predicted=pred_risk,lag_over48=(lag>48).mean(),agent_flip=(action!=fresh[ix,:A]).mean(),flip=(final!=fresh[ix,-1]).mean(),task_error=(final!=truth[ix,-1]).mean(),fresh_error=(fresh[ix,-1]!=truth[ix,-1]).mean(),hours=len(ix)))
        np.savez_compressed(out/'ai_raw'/f'{name}_{seed}_{method}_{b}.npz',dest=dest,u=u,final=final,action=action)
    return rows
if __name__=='__main__':
    (out/'ai_raw').mkdir(exist_ok=True)
    for name in ['Air','Bike']:prepare(name)
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for r in pool.map(run,[(w,s,m) for w in ['Air','Bike'] for s in seeds for m in ['FACD','Calibrated','Popularity','TTL']]):
            rows+=r;pd.DataFrame(rows).to_csv(out/'ai.csv',index=False)
