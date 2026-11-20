"""Only the new finite lease/window and unchanged scientific identity, no VM."""
from datetime import datetime
import unittest

from scripts.colab_cli_20261020.m2_v3 import m2_control as control
from scripts.colab_cli_20261020.m2_v3.m2_common import ROOT, read


class WindowTests(unittest.TestCase):
    def test_actual_frozen_source_and_science_unchanged(self):
        new = control.verify_contract()
        old = read(ROOT / 'plans/pusht_m2_collect_v2_20261021/EXECUTION_CONTRACT.json')
        for key in ('native_config', 'production_assets', 'observation_contract',
                    'collection_units', 'historical_rows_fallback', 'science_ref',
                    'environment_ref', 'history_ref', 'root_limits', 'capacity',
                    'T1', 'backlog', 'closeout_seconds', 'original_baseline_raw'):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(new['supersedes_unrun_budget_contract'], old['contract_id'])

    def test_new_lease_cannot_reset_absolute_or_cumulative_cap(self):
        c = control.verify_contract()
        allocation = datetime.fromisoformat('2026-10-21T20:09:59+08:00').timestamp()
        self.assertEqual(control.runtime_deadline(allocation, c), 1792595032.5427234)
        self.assertLessEqual(c['prior_lease_seconds'] + c['maximum_lease_seconds'], 14400)
        with self.assertRaises(ValueError):
            control.runtime_deadline(allocation, dict(c, maximum_lease_seconds=14400))
        with self.assertRaises(ValueError):
            control.runtime_deadline(c['original_hard_deadline'], c)

    def test_only_new_window_and_smaller_lease(self):
        c = control.verify_contract()
        self.assertEqual(c['maximum_lease_seconds'], 10800)
        self.assertEqual(c['latest_allocation_epoch'],
                         datetime.fromisoformat('2026-10-21T20:10:00+08:00').timestamp())
        self.assertEqual(c['maximum_cpu_assignments'], 1)
        self.assertEqual(c['maximum_gpu_assignments'], 0)
        self.assertEqual(c['maximum_shared_account_decrease_cu'], 2)


if __name__ == '__main__':
    unittest.main()
