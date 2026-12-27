from common import *
import yaml, time,resource,subprocess
from workload import generate_workload
import corrected
def measure(n,s):
    cfg=yaml.safe_load((root/'config.yml').read_text())
    cfg['workload']['agents']=n
    w=generate_workload(cfg,s)
    # Instrument without modifying the original Fig. 3 solver.
    import inspect,textwrap
    src=textwrap.dedent(inspect.getsource(corrected.Controller.solve))
    src=src.replace('if np.array_equal(u,newu) and not nu.any() and raw.max()<=0 and not menu_price.any():break','pass')
    src=src.replace('raw=residual(direct)','start_check=clock(); raw=residual(direct)').replace('cost=self.f[direct]', 'self.verify_time+=clock()-start_check; cost=self.f[direct]')
    assert 'break' not in src and 'self.verify_time' in src
    env=dict(vars(corrected),clock=time.perf_counter)
    exec(src,env)
    start=time.perf_counter()
    c=corrected.Controller(w);c.verify_time=0
    risk,cost=env['solve'](c,3.16227766,'facd')
    dt=time.perf_counter()-start
    ref=pd.read_csv(root/'round2_fig3/raw'/f'corrected_{n}_0.8_{s}.csv').query("method=='facd' and parameter==3.16227766").iloc[0]
    assert abs(ref.cost-cost)+abs(ref.risk-risk)<1e-8
    print(n,s,dt,dt/30,c.verify_time,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,risk,cost,sep=',')
if __name__=='__main__':
    if len(sys.argv)>1:measure(*map(int,sys.argv[1:]))
    else:
        with open(out/'scale.csv','w') as f:
            print('N,seed,seconds,sec_per_round,verification_refinement_seconds,peak_process_MiB,risk,cost',file=f)
            for s in seeds:
                for n in [25,50,100,200,400,800,1000]:
                    print(subprocess.check_output([sys.executable,__file__,str(n),str(s)],text=True).strip(),file=f,flush=True)
