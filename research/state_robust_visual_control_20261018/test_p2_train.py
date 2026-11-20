import unittest

from research.state_robust_visual_control_20261018 import p2_train


class P2TrainTests(unittest.TestCase):
    def test_execution_contract_is_frozen_with_two_sources(self):
        contract, bundles = p2_train.contract_and_bundles()
        self.assertTrue(contract['execution_enabled'])
        self.assertTrue(contract['launch_authorized'])
        self.assertEqual(set(bundles), {'A_DDPM100_FTE', 'B_SIMULATION_EXPERT'})
        self.assertEqual(contract['models'], 8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
