import unittest
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read
from .campaign_budget import plan, plan_next


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]
        cls.contract=read(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        cls.prefix=read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')

    def test_whole_campaign_shortfall_does_not_reduce_scope(self):
        result=plan(contract=self.contract,prefix=self.prefix,
            quota={'total_seconds':108000,'used_seconds':15585.876606,'reserved_seconds':0},
            provider_seconds=2400)
        self.assertEqual(result['schedule_units'],44)
        self.assertEqual(result['campaign_required_seconds'],105600)
        self.assertEqual(result['status'],'WHOLE_CAMPAIGN_NOT_ADMITTED_QUOTA_SHORTFALL')
        self.assertTrue(result['first_unit_admissible'])
        self.assertFalse(result['automatic_scope_reduction'])

    def test_negative_or_nonfinite_quota_is_rejected(self):
        for value in (-1, float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                plan(contract=self.contract,prefix=self.prefix,
                     quota={'total_seconds':value,'used_seconds':0},provider_seconds=1)

    def test_provider_budget_is_not_silently_shrunk(self):
        result=plan(contract=self.contract,prefix=self.prefix,
            quota={'total_seconds':1000,'used_seconds':0},provider_seconds=2400)
        self.assertFalse(result['first_unit_admissible'])
        self.assertEqual(result['provider_seconds'],2400)

    def test_rolling_policy_preserves_scope_without_reserving_all_timeouts(self):
        value=plan_next(contract=self.contract,prefix=self.prefix,
            quota={'total_seconds':108000,'used_seconds':4444.714})
        self.assertTrue(value['next_unit_quota_admissible'])
        self.assertEqual(value['remaining_optimizer_updates'],40000)
        self.assertEqual(value['remaining_timeout_upper_bound_seconds'],105600)
        self.assertIsNone(value['estimated_remaining_seconds'])
        self.assertFalse(value['completion_with_current_quota_guaranteed'])

    def test_rolling_shortfall_pauses_without_shortening_unit(self):
        value=plan_next(contract=self.contract,prefix=self.prefix,next_index=1,
            quota={'total_seconds':5000,'used_seconds':2000,'reserved_seconds':601})
        self.assertEqual(value['status'],'SAVE_AND_PAUSE_NO_NEXT_UNIT_QUOTA')
        self.assertEqual(value['per_unit_budget_seconds'],2400)
        self.assertEqual(value['remaining_optimizer_updates'],40000)
        self.assertFalse(value['automatic_scope_reduction'])

    def test_rolling_complete_and_malformed_cursor(self):
        value=plan_next(contract=self.contract,prefix=self.prefix,next_index=44,
            quota={'total_seconds':5000,'used_seconds':4000})
        self.assertEqual(value['status'],'ALL_UNITS_ACCOUNTED_FOR')
        self.assertEqual(value['remaining_units'],0)
        self.assertFalse(value['next_unit_quota_admissible'])
        with self.assertRaises(ValueError):
            plan_next(contract=self.contract,prefix=self.prefix,next_index=True,
                quota={'total_seconds':5000,'used_seconds':0})


if __name__=='__main__':unittest.main()
