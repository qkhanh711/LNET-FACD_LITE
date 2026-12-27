"""Euclidean specialization of single_service_v1. Independent assignments
certify the fixed-refresh optimum if feasible. Otherwise invoke original solver."""
import ctypes as ct
from pathlib import Path
import numpy as np
from reviewer_single_service_v1 import solver as ref
from reviewer_revision.main_euclidean_frontier import instance
ref.MILP_OPTIONS['threads']=1
lib=ct.CDLL(str(Path(__file__).with_name('refresh.so')))
ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
lib.rates.argtypes=[ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')]+[ptr]*5
lib.rates.restype=None
def rates(j,w,g,theta,cap):
    u=np.zeros_like(cap,order='C')
    lib.rates(len(j),u.size,np.ascontiguousarray(j),*[np.ascontiguousarray(x) for x in (w,g,theta,cap)],u)
    return u

class Controller:
    def __init__(self,w):
        self.w=w
        a,o=np.nonzero(w.active)
        self.o=o
        self.q=w.q[a,o]
        self.g=w.gamma[a,o]
        self.weights=w.psi_true[a,o]*self.q/w.error_denominator
        self.B=w.always_fresh_hop_bytes
        self.f=self.q*w.sizes[o]*w.fresh_hops[a,o]/self.B
        self.r=self.q*w.sizes[o]*w.relay_hops[a].T/self.B
        self.h=w.sizes*w.refresh_hops/self.B
        self.d=np.maximum(w.store_budget,1e-12)
        self.full=None
    def menu(self,b,nu,p,kind):
        w,o=self.w,self.o
        scores=np.zeros_like(self.h)
        if kind=='random':
            scores=np.random.default_rng(w.seed+999).random(scores.shape)
        elif kind=='popularity':
            scores[:]=np.bincount(o,self.q,minlength=w.n_objects)
        else:
            theta=b*self.h+nu/self.d
            fresh=b*self.f+nu[o]*self.q/self.d[o]
            for r in range(w.n_relays):
                u=rates(o,p,self.g,theta[r],w.refresh_cap[r])
                gain=np.maximum(0,fresh-(p*self.g/(u[o]+self.g)+b*self.r[r]))
                scores[r]=np.bincount(o,gain,minlength=w.n_objects)-theta[r]*u
        menu=np.zeros_like(scores,bool)
        for r,s in enumerate(scores):
            left=w.relay_memory[r]
            for j in np.argsort(-s/w.sizes,kind='stable'):
                if s[j]<=0:break
                if w.sizes[j]<=left+1e-9:
                    menu[r,j]=True
                    left-=w.sizes[j]
        assert np.all(menu@w.sizes<=w.relay_memory+1e-7)
        return menu
    def solve(self,b,kind,xi=None):
        w,o=self.w,self.o
        p=self.q/w.error_denominator if kind=='nodag' else self.weights
        nu=np.zeros(w.n_objects)
        best=np.inf
        menu=None
        for t in range(30 if xi is None else 1):
            if menu is None or (t%5==0 and kind in ('facd','nodag') and not np.array_equal(nu,menu_price)):
                menu_price=nu.copy()
                new=self.menu(b,nu,p,kind)
                u=new*(w.mu if menu is None else np.where(menu,u,w.mu))
                menu=new
                rr,ii=np.nonzero(menu[:,o])
                jj=rr*w.n_objects+o[ii]
                g=self.g[ii]
                relay=self.r[rr,ii]
                def choose(rate,price):
                    x=rate.ravel()[jj]
                    risk=g/(g+x) if xi is None else 1+x/g*np.expm1(-g/np.maximum(x,1e-100))
                    c=p[ii]*risk+b*relay
                    low=b*self.f+price[o]*self.q/self.d[o]
                    fresh=low.copy()
                    np.minimum.at(low,ii,c)
                    take=(c==low[ii])&(c<fresh[ii])
                    sel=np.flatnonzero(take)
                    if len(np.unique(ii[sel]))<len(sel):
                        sel=sel[np.unique(ii[sel],return_index=True)[1]]
                    direct=np.ones(len(o),bool)
                    direct[ii[sel]]=False
                    return direct,sel,risk
            if xi is not None:u=menu*np.minimum(w.mu*xi,w.refresh_cap)
            direct,sel,_=choose(u,nu)
            if xi is None:
                newu=rates(jj[sel],p[ii[sel]],g[sel],b*self.h+nu/self.d,w.refresh_cap)
            else:
                avail=w.store_budget-np.bincount(o[direct],self.q[direct],minlength=w.n_objects)
                newu=u*np.clip(avail/np.maximum(u.sum(0),1e-100),0,1)
            def residual(d):
                return (np.bincount(o[d],self.q[d],minlength=w.n_objects)+newu.sum(0))/self.d-1
            raw=residual(direct)
            _,_,risk=choose(newu,np.zeros_like(nu))
            if xi is None:direct,sel,risk=choose(newu,np.zeros_like(nu))
            if raw.max()>1e-9 or residual(direct).max()>1e-9:
                if self.full is None:self.full=instance(w.cfg,w.seed)[0]
                I=self.full
                if kind=='nodag':
                    import dataclasses
                    I=dataclasses.replace(I,psi=np.ones_like(I.psi))
                L=ref.Layout(I,menu)
                if raw.max()>1e-9:
                    assert xi is None
                    d,s,_=choose(u,nu)
                    assignment=np.full(len(o),-1)
                    assignment[ii[s]]=rr[s]
                    z=np.zeros(L.n)
                    z[:L.nx]=assignment[L.pair]==L.relay
                    L.pack_u(z,newu)
                    z,_=ref.repair(L,z,b)
                    newu=L.unpack_u(z)
                if xi is None:
                    z=ref.fixed_refresh_assignment(L,newu,b)
                    assert z[L.drop_start:].sum()==0
                    used=(z[:L.nx]>.5)&(L.relay>=0)
                    sel=np.flatnonzero(np.isin(rr*len(o)+ii,L.relay[used]*len(o)+L.pair[used]))
                    direct=np.ones(len(o),bool)
                    direct[ii[sel]]=False
                    risk=g/(g+newu.ravel()[jj])
                else:
                    # Retain the original periodic assignment after proportional repair.
                    direct,sel,_=choose(u,nu)
            assert residual(direct).max()<1e-6 and len(sel)+direct.sum()==len(o)
            assert np.all(newu<=w.refresh_cap*menu+1e-9)
            cost=self.f[direct].sum()+relay[sel].sum()+(newu*self.h).sum()
            obj=(p[ii[sel]]*risk[sel]).sum()+b*cost
            if obj<best:
                best=obj
                result=((self.weights[ii[sel]]*risk[sel]).sum(),cost)
            if np.array_equal(u,newu) and not nu.any() and raw.max()<=0 and not menu_price.any():break
            nu=np.maximum(0,nu+.5/(t+1)**.6*raw)
            u=newu
        return result

def sweep(w,c,default):
    s=Controller(w)
    rows=[]
    for beta in c['solver']['beta_grid']:
        for kind in (['facd','popularity','nodag','random'] if default else ['facd','popularity']):
            rows.append((kind,beta,0,*s.solve(beta,kind)))
        if default:
            for xi in c['baselines']['facd_no_wf']['xi_values']:
                result=s.solve(beta,'periodic',xi)
                rows.append(('NoWF',beta,xi,*result))
                if xi==1:rows.append(('Static',beta,xi,*result))
    if default:rows.append(('NoRelay',0,0,0,1))
    return rows
