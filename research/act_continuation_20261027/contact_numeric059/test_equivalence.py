import copy
import math
import unittest
from .equivalence import compare

class Checks(unittest.TestCase):
    def setUp(self):
        self.expected=dict(block_xy=[0.27221790017929975,-0.012301121156162782],target_xy=[.25,0.],dxy=.025395918374335743,integration=[1.,2.],yaw_error_deg=3.)
        self.actual=copy.deepcopy(self.expected);self.actual['dxy']=.02539591837433574
    def test_adjacent_distance_and_exact_primary(self):self.assertTrue(compare(self.actual,self.expected)['accepted'])
    def test_integration_one_ulp_rejected(self):
        self.actual['integration'][0]=math.nextafter(1.,2.)
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_coordinate_change_rejected(self):
        self.actual['block_xy'][0]=math.nextafter(self.actual['block_xy'][0],1.)
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_yaw_change_rejected(self):
        self.actual['yaw_error_deg']=math.nextafter(3.,4.)
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_large_distance_error_rejected(self):
        for _ in range(100):self.actual['dxy']=math.nextafter(self.actual['dxy'],1.)
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_identically_wrong_distance_rejected(self):
        self.actual['dxy']=self.expected['dxy']=.04
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_nonfinite_rejected(self):
        self.actual['integration'][0]=float('nan')
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_missing_field_rejected(self):
        del self.actual['integration']
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_subnormal_unqualified(self):
        self.actual=self.expected=dict(block_xy=[1e-200,0.],target_xy=[0.,0.],dxy=1e-200)
        self.assertFalse(compare(self.actual,self.expected)['accepted'])
    def test_zero(self):
        state=dict(block_xy=[0.,0.],target_xy=[0.,0.],dxy=0.)
        self.assertTrue(compare(state,state)['accepted'])

if __name__=='__main__':unittest.main()
