import itertools,unittest
import numpy as np
from reviewer_revision.model import make_instance,Layout
from .solver import solve,fixed_refresh_assignment
class SingleServiceTests(unittest.TestCase):
 def test_binary_subproblem_against_enumeration(self):
  I=make_instance(seed=42,agents=2,objects=2,relays=1,stores=1,memory_fraction=1,capacity_factor=.7,store_factor=.8)
  L=Layout(I,np.ones((1,2),bool));u=np.minimum(I.upper,.01)
  z=fixed_refresh_assignment(L,u,.3);c=L.risk_cost(u)+.3*L.B;best=None
  choices=[list(np.flatnonzero(L.pair==i))+[L.drop_start+i] for i in range(I.pairs)]
  for selected in itertools.product(*choices):
   v=np.zeros(L.n);L.pack_u(v,u);v[list(selected)]=1
   if np.max(L.A@v-1,initial=0)<=1e-9:
    key=(float(L.drop_cost@v),float(c@v))
    if best is None or key<best:best=key
  self.assertIsNotNone(best);self.assertAlmostEqual(float(L.drop_cost@z),best[0],places=8);self.assertAlmostEqual(float(c@z),best[1],places=8)
 def test_stressed_outputs_and_objective_scaling(self):
  for sf in [.5,1.2]:
   I=make_instance(seed=17,agents=8,objects=8,relays=2,capacity_factor=sf,store_factor=sf)
   L,z,m,logs=solve(I,beta=.3,iterations=8)
   self.assertEqual(m['fractional_pairs'],0)
   self.assertLess(m['max_capacity_violation'],1e-6);self.assertLess(m['max_store_violation'],1e-6)
   np.testing.assert_allclose(z[:L.nx],np.rint(z[:L.nx]),atol=1e-10)
   np.testing.assert_allclose(z[L.drop_start:],np.rint(z[L.drop_start:]),atol=1e-10)
   self.assertAlmostEqual((m['error']*I.D+m['beta_raw']*m['bytes_norm']*I.B0)/I.D,m['objective'],places=12)
if __name__=='__main__':unittest.main()
