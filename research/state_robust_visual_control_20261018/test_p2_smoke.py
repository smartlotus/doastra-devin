import unittest

from research.state_robust_visual_control_20261018 import p2_smoke


class P2SmokeTests(unittest.TestCase):
    def test_smoke_entry_requires_no_launch(self):
        self.assertTrue(callable(p2_smoke.run))


if __name__ == '__main__':
    unittest.main(verbosity=2)
