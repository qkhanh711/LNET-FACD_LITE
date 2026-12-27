from bounded import *
def run(job):
    n,c,s=job
    network.out=lfu.out=out/f'n{n}'
    (network.out/'network').mkdir(parents=True,exist_ok=True)
    network.conditions[c]['agents']=n
    lfu.run((c,s),fixed=True)
    for m in ('facd','nodag','none','popularity'):
        network.work((c,s,m,.3))
    print(job,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        fs={p.submit(run,(n,c,s)):(n,c,s) for n in [12,48] for c in ['default','bottleneck'] for s in seeds}
        for f in as_completed(fs):
            if f.exception():print(fs[f],f.exception(),flush=True)
    assert all(f.exception() is None for f in fs)
