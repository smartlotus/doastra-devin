"""A04 qualification and formal collection share the original stage caps."""
from pathlib import Path
import sys
import unittest

# Bind the task package before legacy host helpers expose the root checkout.
from research.ab_a import a04_pair_data, a04_gate_training, a04_native_pairs

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'research/ab_a'))
from freeze_a04_pair import remaining_stage_budget


class StageBudgetTests(unittest.TestCase):
    def test_full_qualification_reservation_stays_inside_original_stage(self):
        qualification = dict(run_id='ab_a_a04_pair_20261111_001', mode='RESTORE_QUALIFICATION',
            binding='a'*64, active_seconds=1800,
            limits=dict(controls=25, capture_controls=7, branch_controls=18, active_queries=8))
        budget = remaining_stage_budget(qualification)
        self.assertEqual(budget['remaining'], dict(active_seconds=12600, controls=79975,
            capture_controls=15993, branch_controls=63982, active_queries=15992))
        for key, maximum in budget['original'].items():
            self.assertEqual(budget['remaining'][key]+budget['reserved_qualification'][key], maximum)
        qualification['active_seconds'] = 14400
        with self.assertRaises(ValueError):
            remaining_stage_budget(qualification)


if __name__ == '__main__':
    unittest.main()
