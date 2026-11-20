"""Pure CPU tests for predeclared prospective selection and bounded exits."""
import unittest
from research.matched_labeler_science.rules import CutSelector,registered_prefixes,live_path_take,final_exit


class RulesTests(unittest.TestCase):
    def test_four_fixed_attempts_in_root_then_condition_order(self):
        rows=registered_prefixes()
        self.assertEqual([r['root'] for r in rows],[2036102010]*2+[2036102011]*2)
        self.assertEqual([r['condition']['id'] for r in rows],['home','target_x_p030']*2)

    def test_initial_state_counts_and_seven_states_mean_six_controls(self):
        selector=CutSelector()
        self.assertEqual([selector.observe(.014,8) for _ in range(7)],[False]*6+[True])
        self.assertFalse(selector.observe(.014,8))

    def test_gap_is_not_merged_and_future_success_does_not_retroselect(self):
        selector=CutSelector()
        for _ in range(6):self.assertFalse(selector.observe(.014,6))
        self.assertFalse(selector.observe(.016,6))
        for _ in range(6):self.assertFalse(selector.observe(.014,6))
        self.assertFalse(selector.observe(.014,5))
        self.assertFalse(selector.observe(.014,7))

    def test_already_selected_root_cannot_get_second_condition_cut(self):
        selector=CutSelector(selected=True)
        self.assertFalse(any(selector.observe(.014,9) for _ in range(12)))

    def test_long_trial_path_cannot_exceed_live_or_absolute_remaining(self):
        self.assertEqual(live_path_take(429,0,0,100),6)
        self.assertEqual(live_path_take(429,10,118,200),2)
        self.assertEqual(live_path_take(429,10,100,999),1)
        self.assertEqual(live_path_take(429,10,120,200),0)
        self.assertEqual(live_path_take(429,429,20,200),0)

    def test_witness_requires_two_roots_and_rescue_without_baseline_only(self):
        rows=[dict(root=root,controller=controller,valid=True,success=controller=='primitive') for root in (1,2) for controller in ('teacher','primitive')]
        self.assertEqual(final_exit(4,2,rows),'TWO_STATE_FIRST_HIT_WITNESS')
        for row in rows:row['success']=True
        self.assertEqual(final_exit(4,2,rows),'NOT_QUALIFIED_AT_THIS_SCOPE')
        self.assertEqual(final_exit(4,1,rows[:2]),'SCOPE_NOT_OBSERVED_OR_INCOMPLETE')
        self.assertEqual(final_exit(4,2,rows,technical_error=True),'INCOMPLETE_TECHNICAL_NO_REPLAY')


if __name__=='__main__':unittest.main()
