"""Price-guided mixed discrete/continuous heuristic; no global convergence claim.
Trial rates relax shared capacities. Duals see trial residuals; execution uses
lexicographic LP repair preserving demand with explicit dropped-demand slack.
"""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from reviewer_revision.model import Layout,path_cost

LP_OPTIONS=dict(primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8)

def scalar_refresh(weights,gamma,theta,upper,tolerance=1e-10):
    weights=np.asarray(weights);gamma=np.asarray(gamma)
    mask=(weights>0)&(gamma>0);weights=weights[mask];gamma=gamma[mask]
    if upper<=0 or not len(weights):return 0.
    def g(u):return float(np.sum(weights*gamma/(u+gamma)**2))
    if g(0)<=theta:return 0.
    if g(upper)>=theta:return float(upper)
    lo=0.;hi=float(upper)
    for _ in range(100):
        mid=(lo+hi)/2
        if g(mid)>theta:lo=mid
        else:hi=mid
        if hi-lo<=tolerance*max(1.,upper):break
    return (lo+hi)/2


def menu_rule(I,beta,lam,nu,kind='facd',psi=None):
    psi=I.psi if psi is None else psi
    scores=np.zeros((I.relays,I.objects));demand=np.bincount(I.pair_o,weights=I.q,minlength=I.objects)
    if kind=='none':return np.zeros_like(scores,dtype=bool)
    for r in range(I.relays):
        for o in range(I.objects):
            ids=np.flatnonzero(I.pair_o==o)
            if not len(ids):continue
            if kind=='popularity':scores[r,o]=demand[o];continue
            if kind=='random':continue
            path=I.refresh_paths[r][o]
            theta=beta*I.sizes[o]*path_cost(path)/I.B0+sum(lam[e]/I.capacity[e] for e in path)*I.sizes[o]+nu[o]/max(I.store[o],1e-12)
            preview=scalar_refresh(psi[ids]*I.q[ids]/I.D,I.gamma[ids],theta,I.upper[r,o])
            gain=0.
            for i in ids:
                fresh=beta*I.q[i]*I.sizes[o]*path_cost(I.fresh_paths[i])/I.B0
                fresh+=I.q[i]*I.sizes[o]*sum(lam[e]/I.capacity[e] for e in I.fresh_paths[i])+nu[o]*I.q[i]/max(I.store[o],1e-12)
                risk=I.gamma[i]/(preview+I.gamma[i]) if I.gamma[i]>0 else 0.
                relay=psi[i]*I.q[i]*risk/I.D+beta*I.q[i]*I.sizes[o]*path_cost(I.relay_paths[r][i])/I.B0
                relay+=I.q[i]*I.sizes[o]*sum(lam[e]/I.capacity[e] for e in I.relay_paths[r][i])
                gain+=max(0.,fresh-relay)
            scores[r,o]=max(0.,gain-theta*preview)
    if kind=='random':scores=np.random.default_rng(I.seed+999).random(scores.shape)
    menu=np.zeros_like(scores,dtype=bool)
    for r in range(I.relays):
        remaining=I.memory[r]
        # Deterministic tie-breaking by object ID; scores are heuristic relative to fresh.
        order=np.lexsort((np.arange(I.objects),-scores[r]/I.sizes))
        for o in order:
            if scores[r,o]>0 and I.sizes[o]<=remaining+1e-9:menu[r,o]=True;remaining-=I.sizes[o]
    return menu


MILP_OPTIONS=dict(mip_rel_gap=1e-9,time_limit=30.0,presolve=True)

def integer_optimize(L,c,lower=None,upper=None,extra=None,extra_rhs=None):
    lo=np.zeros(L.n) if lower is None else np.asarray(lower,dtype=float).copy()
    hi=np.ones(L.n) if upper is None else np.asarray(upper,dtype=float).copy()
    integ=np.zeros(L.n,dtype=int);integ[:L.nx]=1;integ[L.drop_start:]=1
    A=L.A if extra is None else sparse.vstack([L.A,extra],format='csc')
    rhs=np.ones(L.A.shape[0]) if extra is None else np.r_[np.ones(L.A.shape[0]),extra_rhs]
    res=milp(c,integrality=integ,bounds=Bounds(lo,hi),constraints=[LinearConstraint(A,-np.inf,rhs),LinearConstraint(L.E,np.ones(L.I.pairs),np.ones(L.I.pairs))],options=MILP_OPTIONS)
    if res.status==2:return None
    if not res.success:raise RuntimeError('Integer subproblem did not certify its requested gap: '+res.message)
    z=res.x.copy()
    z[:L.nx]=np.rint(z[:L.nx]);z[L.drop_start:]=np.rint(z[L.drop_start:])
    z[L.nx:L.drop_start]=np.clip(z[L.nx:L.drop_start],0,1)
    if np.max(L.A@z-1,initial=0)>1e-6 or np.max(np.abs(L.E@z-1))>1e-8:raise RuntimeError('Integer rounding failed feasibility')
    return z


def repair(L,trial,beta):
    """Minimize whole-pair weighted drops, then refresh proximity with service fixed."""
    # A feasible zero-drop binary trial already has the lexicographic optimum.
    if np.max(L.A@trial-1,initial=0)<=1e-9:return trial.copy(),0.0
    first=integer_optimize(L,L.drop_cost)
    if first is None:raise RuntimeError('Whole-pair admission unexpectedly infeasible')
    minimum=float(L.drop_cost@first)
    # Fix the minimum-drop integer choices; optimize only continuous refresh proximity.
    n=L.n;nv=L.nv
    if not nv:return first,minimum
    selector=sparse.csc_matrix((np.ones(nv),(np.arange(nv),L.nx+np.arange(nv))),shape=(nv,n))
    eye=sparse.eye(nv,format='csc')
    A=sparse.vstack([sparse.hstack([L.A,sparse.csc_matrix((L.A.shape[0],nv))]),sparse.hstack([selector,-eye]),sparse.hstack([-selector,-eye])],format='csc')
    rhs=np.r_[np.ones(L.A.shape[0]),trial[L.nx:L.drop_start],-trial[L.nx:L.drop_start]]
    eq=sparse.hstack([L.E,sparse.csc_matrix((L.I.pairs,nv))],format='csc')
    bounds=[(float(first[j]),float(first[j])) if j<L.nx or j>=L.drop_start else (0,1) for j in range(n)]+[(0,None)]*nv
    result=linprog(np.r_[np.zeros(n),np.ones(nv)/max(nv,1)],A_ub=A,b_ub=rhs,A_eq=eq,b_eq=np.ones(L.I.pairs),bounds=bounds,method='highs',options=LP_OPTIONS)
    if not result.success:raise RuntimeError('Fixed-service refresh repair LP failed: '+result.message)
    z=result.x[:n].copy();z[:L.nx]=first[:L.nx];z[L.drop_start:]=first[L.drop_start:]
    return z,minimum


def fixed_refresh_assignment(L,u,beta,allow_drop=True):
    c=L.risk_cost(u)+beta*L.B;lo=np.zeros(L.n);hi=np.ones(L.n)
    for j,(r,o) in enumerate(L.ro):lo[L.nx+j]=hi[L.nx+j]=u[r,o]/L.I.upper[r,o]
    if not allow_drop:
        hi[L.drop_start:]=0
        return integer_optimize(L,c,lo,hi)
    first=integer_optimize(L,L.drop_cost,lo,hi)
    if first is None:return None
    return integer_optimize(L,c,lo,hi,sparse.csr_matrix(L.drop_cost.reshape(1,-1)),float(L.drop_cost@first)+1e-10)


def solve(I,beta=.1,iterations=30,menu_kind='facd',initial='mutation',step=.5,
          menu_period=5,psi=None,price_rule='trial',initial_menu=None):
    begin=time.perf_counter();psi=I.psi if psi is None else psi
    lam=np.zeros(len(I.edges));nu=np.zeros(I.objects)
    menu=menu_rule(I,beta,lam,nu,kind=menu_kind,psi=psi) if initial_menu is None else initial_menu.copy()
    u=np.where(menu,np.minimum(I.mu[None,:],I.upper),0.)
    if initial=='zero':u[:]=0.
    elif initial=='cap':u=np.where(menu,I.upper,0.)
    elif initial=='random':u=np.random.default_rng(I.seed+100).random(u.shape)*I.upper*menu
    log=[];best=None;best_key=None;previous_menu=menu.copy()
    for t in range(iterations):
        round_start=time.perf_counter()
        if t and t%menu_period==0 and menu_kind=='facd' and initial_menu is None:
            menu=menu_rule(I,beta,lam,nu,psi=psi)
            u=np.where(menu,np.where(previous_menu,u,np.minimum(I.mu[None,:],I.upper)),0.)
        L=Layout(I,menu);trial=np.zeros(L.n)
        cost=L.risk_cost(u,psi)+beta*L.B+L.A.T@np.r_[lam,nu]
        # Independent priced assignment; shared capacities are deliberately relaxed here.
        for i in range(I.pairs):
            ids=np.flatnonzero(L.pair==i);j=ids[np.argmin(cost[ids])];trial[j]=1.
        newu=np.zeros_like(u)
        for r,o in L.ro:
            ids=np.flatnonzero((L.relay==r)&(I.pair_o[L.pair]==o))
            pair=L.pair[ids];weights=psi[pair]*I.q[pair]*trial[ids]/I.D
            path=I.refresh_paths[r][o]
            theta=beta*I.sizes[o]*path_cost(path)/I.B0+I.sizes[o]*sum(lam[e]/I.capacity[e] for e in path)+nu[o]/max(I.store[o],1e-12)
            newu[r,o]=scalar_refresh(weights,I.gamma[pair],theta,I.upper[r,o])
        L.pack_u(trial,newu)
        raw=L.A@trial-1
        repair_start=time.perf_counter();z,min_drop=repair(L,trial,beta)
        repair_time=time.perf_counter()-repair_start
        # Binary assignment refinement at fixed repaired refresh rates.
        improved=fixed_refresh_assignment(L,L.unpack_u(z),beta)
        if improved is not None:z=improved
        metrics=L.metrics(z,beta)
        if metrics['fractional_pairs']!=0:raise RuntimeError('Split service detected')
        if max(metrics['max_capacity_violation'],metrics['max_store_violation'],metrics['demand_conservation_error'])>1e-6:raise RuntimeError('repair failed verification')
        residual=raw if price_rule=='trial' else np.asarray(L.A@z-1)
        eta=step/(t+1)**.6
        prices=np.maximum(0,np.r_[lam,nu]+eta*residual)
        lam=prices[:len(I.edges)];nu=prices[len(I.edges):]
        key=(float(L.drop_cost@z),metrics['objective'])
        if best is None or key<best_key:best=(L,z.copy(),metrics.copy());best_key=key
        row=dict(iteration=t,step_size=eta,trial_objective=L.metrics(trial,beta)['objective'],
            trial_max_link_violation=float(max(0,raw[:len(I.edges)].max(initial=0))),
            trial_max_store_violation=float(max(0,raw[len(I.edges):].max())),
            max_link_price=float(lam.max(initial=0)),max_store_price=float(nu.max()),
            menu_changes=int(np.sum(menu!=previous_menu)),repair_success=True,
            repair_min_weighted_drop=min_drop,repair_seconds=repair_time,
            round_seconds=time.perf_counter()-round_start,best_objective=best[2]['objective'],best_drop_fraction=best[2]['drop_fraction'],weighted_drop=float(L.drop_cost@z),**metrics)
        log.append(row)
        # Trial proposals evolve from feasible refresh. Prices always see pre-repair load.
        u=L.unpack_u(z);previous_menu=menu.copy()
    L,z,metrics=best
    metrics.update(runtime_seconds=time.perf_counter()-begin,iterations=iterations,
                   menu_kind=menu_kind,initialization=initial,beta=beta,beta_raw=beta*I.D/I.B0,seed=I.seed,variant='single_service_v1')
    return L,z,metrics,log
