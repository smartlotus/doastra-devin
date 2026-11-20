import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'reports/control_induced_transfer_preparation_20261015/result_denominators.py'
spec=importlib.util.spec_from_file_location('transfer_result_denominators',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class DenominatorTests(unittest.TestCase):
    def rows(self,successes,failures,losses=0):
        return [{'root_seed':i,'valid':True,'control_success':i<successes,
            'candidate_success':losses<=i<successes} for i in range(successes+failures)]

    def test_identical_zero_wins_have_different_conditional_opportunities(self):
        all_fail=module.summarize(self.rows(0,12))
        some_succeed=module.summarize(self.rows(4,8))
        self.assertEqual(all_fail['candidate_only_all_pairs_zero_event_95_upper'],some_succeed['candidate_only_all_pairs_zero_event_95_upper'])
        self.assertAlmostEqual(all_fail['conditional_rescue_zero_event_95_upper'],1-.05**(1/12))
        self.assertAlmostEqual(some_succeed['conditional_rescue_zero_event_95_upper'],1-.05**(1/8))

    def test_successful_sentinel_has_damage_denominator_but_no_rescue_denominator(self):
        result=module.summarize(self.rows(8,0))
        self.assertIsNone(result['conditional_rescue_rate'])
        self.assertIsNone(result['conditional_rescue_zero_event_95_upper'])
        self.assertEqual(result['conditional_damage_rate'],0)
        self.assertAlmostEqual(result['conditional_damage_zero_event_95_upper'],1-.05**(1/8))

    def test_observed_damage_is_not_reported_as_zero_damage(self):
        result=module.summarize(self.rows(8,0,losses=1))
        self.assertEqual(result['conditional_damage_rate'],1/8)
        self.assertIsNone(result['conditional_damage_zero_event_95_upper'])
        self.assertEqual(result['paired_difference_pp'],-12.5)

if __name__=='__main__':unittest.main()
