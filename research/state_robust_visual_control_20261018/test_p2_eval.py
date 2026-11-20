import unittest

from research.state_robust_visual_control_20261018 import p2_eval


class P2EvalTests(unittest.TestCase):
    def test_registered_conditions_and_fail_closed_entry(self):
        values = p2_eval.conditions()
        self.assertEqual([v['id'] for v in values], [
            'home', 'target_x_m030', 'target_x_p030', 'target_y_m030', 'target_y_p030'])
        self.assertTrue(p2_eval.EXECUTION_CONTRACT.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
