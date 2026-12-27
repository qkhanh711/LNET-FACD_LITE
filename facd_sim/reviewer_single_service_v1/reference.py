"""Small-instance global bounds by menu enumeration and refresh-interval B&B.
For each interval, risk at its upper refresh endpoints lower-bounds every risk
coefficient in that box. The resulting binary-assignment MILP is a
valid lower bound via its dual bound, retaining capacities and prohibiting drops.
Feasible upper bounds fix refresh rates and solve binary assignment MILPs. Exhaustion or
an explicit gap certificate is required; a node limit is never called exact.
"""
import heapq,itertools,time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from reviewer_revision.model import Layout
from .solver import fixed_refresh_assignment,LP_OPTIONS,MILP_OPTIONS


def interval_reference(I,beta=.1,node_limit=2000,gap_tolerance=.01):
    start=time.perf_counter();queue=[];counter=itertools.count();UB=float('inf');incumbent=None;nodes=0
    def lower(L,lo,hi):
        u=np.zeros((I.relays,I.objects))
        for j,(r,o) in enumerate(L.ro):u[r,o]=hi[j]
        c=L.risk_cost(u)+beta*L.B
        bounds=[(0,1)]*L.n
        for j,(r,o) in enumerate(L.ro):bounds[L.nx+j]=(lo[j]/I.upper[r,o],hi[j]/I.upper[r,o])
        for j in range(L.drop_start,L.n):bounds[j]=(0,0)
        integ=np.zeros(L.n,dtype=int);integ[:L.nx]=1;integ[L.drop_start:]=1
        res=milp(c,integrality=integ,bounds=Bounds([v[0] for v in bounds],[v[1] for v in bounds]),constraints=[LinearConstraint(L.A,-np.inf,np.ones(L.A.shape[0])),LinearConstraint(L.E,np.ones(I.pairs),np.ones(I.pairs))],options=MILP_OPTIONS)
        if res.status==2:return float('inf'),None
        if not res.success:raise RuntimeError('Reference lower MILP failed: '+res.message)
        return float(res.mip_dual_bound),res.x

    def sample(L,lo,hi,proposal):
        nonlocal UB,incumbent
        for rates in [lo,(lo+hi)/2,hi,proposal]:
            u=np.zeros((I.relays,I.objects))
            for j,(r,o) in enumerate(L.ro):u[r,o]=rates[j]
            z=fixed_refresh_assignment(L,u,beta,allow_drop=False)
            if z is not None:
                value=L.metrics(z,beta)['objective']
                if value<UB:UB=value;incumbent=(L,z)
    if I.relays*I.objects>10:raise ValueError('Reference enumeration restricted to <=10 binary menu variables')
    for bits in itertools.product([False,True],repeat=I.relays*I.objects):
        menu=np.array(bits).reshape(I.relays,I.objects)
        if np.any((menu*I.sizes).sum(axis=1)>I.memory+1e-8):continue
        L=Layout(I,menu);lo=np.zeros(L.nv);hi=np.array([I.upper[r,o] for r,o in L.ro])
        lb,z=lower(L,lo,hi)
        if not np.isfinite(lb):continue
        proposal=np.array([z[L.nx+j]*I.upper[r,o] for j,(r,o) in enumerate(L.ro)])
        sample(L,lo,hi,proposal)
        if L.nv:heapq.heappush(queue,(lb,next(counter),L,lo,hi))
        elif lb<UB:UB=lb;incumbent=(L,z)
    history=[]
    while queue and nodes<node_limit:
        global_lb=min(UB,queue[0][0]);gap=(UB-global_lb)/max(abs(UB),1e-12)
        if gap<=gap_tolerance:break
        lb,_,L,lo,hi=heapq.heappop(queue)
        if lb>=UB:continue
        widths=(hi-lo)/np.array([I.upper[r,o] for r,o in L.ro]);j=int(np.argmax(widths));mid=(lo[j]+hi[j])/2
        if widths[j]<1e-12:raise RuntimeError('Interval width exhausted before certificate')
        for side in [0,1]:
            low=lo.copy();high=hi.copy()
            if side==0:high[j]=mid
            else:low[j]=mid
            value,z=lower(L,low,high);nodes+=1
            if value>=UB or z is None:continue
            proposal=np.array([z[L.nx+j]*I.upper[r,o] for j,(r,o) in enumerate(L.ro)])
            sample(L,low,high,proposal)
            heapq.heappush(queue,(value,next(counter),L,low,high))
        if nodes%20==0:history.append(dict(nodes=nodes,lower=min(UB,queue[0][0]) if queue else UB,upper=UB))
    LB=min(UB,queue[0][0]) if queue else UB
    return dict(lower_bound=LB,upper_bound=UB,relative_gap=(UB-LB)/max(abs(UB),1e-12),
        nodes=nodes,runtime_seconds=time.perf_counter()-start,
        certificate='relative_gap_tolerance' if (UB-LB)/max(abs(UB),1e-12)<=gap_tolerance else 'node_limit_with_valid_bounds'),incumbent,history
