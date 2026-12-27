import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from .model import make_instance, Layout
from .solver import solve,scalar_refresh,repair
from .reference import interval_reference

class RevisionTests(unittest.TestCase):
    def test_heterogeneous_scalar_matches_independent_minimization(self):
        rng=np.random.default_rng(83)
        for _ in range(30):
            g=np.exp(rng.uniform(-8,0,5));w=rng.random(5);U=.5;theta=10**rng.uniform(-2,3)
            u=scalar_refresh(w,g,theta,U)
            fun=lambda x:np.sum(w*g/(U*x+g))+theta*U*x
            ref=minimize_scalar(fun,bounds=(0,1),method='bounded',options={'xatol':1e-13})
            expected=min(fun(0),fun(1),ref.fun)
            self.assertLessEqual(abs(fun(u/U)-expected),1e-8)
    def test_scalar_endpoints_and_zero_risk(self):
        self.assertEqual(scalar_refresh([1],[1],2,1),0)
        self.assertEqual(scalar_refresh([1],[1],.1,1),1)
        self.assertEqual(scalar_refresh([1],[0],0,1),0)
        self.assertEqual(scalar_refresh([1],[1],0,0),0)
    def test_homogeneous_special_case(self):
        got=scalar_refresh([1,2],[.1,.1],1,10)
        self.assertAlmostEqual(got,np.sqrt(.3)-.1,8)
    def test_graph_paths_are_contiguous(self):
        I=make_instance(agents=4,objects=4,relays=1)
        for path in I.fresh_paths+I.relay_paths[0]+I.refresh_paths[0]:
            for a,b in zip(path[:-1],path[1:]):self.assertEqual(I.edges[a][1],I.edges[b][0])
        self.assertTrue(all(float(len(p)).is_integer() for p in I.fresh_paths))
    def test_fractional_repair_and_measured_drops(self):
        I=make_instance(agents=4,objects=4,relays=1,capacity_factor=.4)
        L=Layout(I,np.zeros((1,4),bool));trial=np.zeros(L.n);trial[:L.nx]=1
        z,_=repair(L,trial,.1);m=L.metrics(z,.1)
        self.assertGreater(m['drop_fraction'],0)
        self.assertLess(m['max_capacity_violation'],1e-7)
        self.assertLess(m['demand_conservation_error'],1e-7)
        self.assertTrue(np.any((z[:L.nx]>1e-6)&(z[:L.nx]<1-1e-6)))
    def test_trial_price_increases_repaired_price_stays_zero(self):
        I=make_instance(agents=4,objects=4,relays=1,capacity_factor=.4,store_factor=.5)
        empty=np.zeros((1,4),bool)
        *_,correct=solve(I,iterations=4,initial_menu=empty,price_rule='trial')
        *_,broken=solve(I,iterations=4,initial_menu=empty,price_rule='repaired')
        self.assertGreater(correct[-1]['max_link_price'],0)
        self.assertGreater(correct[-1]['max_store_price'],0)
        self.assertLess(broken[-1]['max_link_price'],1e-7)
        self.assertLess(broken[-1]['max_store_price'],1e-7)
    def test_normalization_identity(self):
        I=make_instance(agents=4,objects=4,relays=1)
        L,z,m,_=solve(I,iterations=2)
        R=m['error']*I.D;B=m['bytes_norm']*I.B0;beta_raw=.1*I.D/I.B0
        self.assertAlmostEqual((R+beta_raw*B)/I.D,m['objective'],12)
    def test_reference_bound_contains_heuristic_when_feasible(self):
        I=make_instance(agents=3,objects=2,relays=1,stores=1,capacity_factor=1.5,memory_fraction=.8)
        ref,_,_=interval_reference(I,node_limit=20,gap_tolerance=.1)
        L,z,m,_=solve(I,iterations=3,beta=.1)
        self.assertLessEqual(ref['lower_bound'],ref['upper_bound']+1e-8)
        if m['drop_fraction']<1e-7:self.assertLessEqual(ref['lower_bound'],m['objective']+1e-8)

if __name__=='__main__':unittest.main()
