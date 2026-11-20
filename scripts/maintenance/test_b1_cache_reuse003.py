import unittest
from scripts.maintenance.b1_cache_reuse003 import old_boundary

class Boundary(unittest.TestCase):
    def test_fixed_old_scope(self):
        for index in (1,3,4):old_boundary(index,6)
    def test_current_predecessor_rejected(self):
        with self.assertRaises(ValueError):old_boundary(4,5)
    def test_unapproved_old_and_future_rejected(self):
        for index in (0,2,5,6,7):
            with self.assertRaises(ValueError):old_boundary(index,10)

if __name__=='__main__':unittest.main()
