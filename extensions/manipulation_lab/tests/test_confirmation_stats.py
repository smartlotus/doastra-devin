"""C7 confirmation statistics: intervals, paired contrasts, pre-registration helper."""
import unittest

from manipulation_lab.confirmation_stats import (confirmation_summary, minimum_detectable_effect,
                                                paired_difference, wilson_interval)


class WilsonTests(unittest.TestCase):
    def test_known_intervals(self):
        self.assertEqual(wilson_interval(0, 4)["low"], 0.0)
        self.assertLess(wilson_interval(0, 4)["high"], .6)
        self.assertGreater(wilson_interval(4, 4)["low"], .5)
        self.assertAlmostEqual(wilson_interval(5, 10)["rate"], .5)

    def test_interval_brackets_the_rate_and_narrows_with_n(self):
        small = wilson_interval(2, 10)
        large = wilson_interval(20, 100)
        self.assertLess(small["low"], small["rate"] < small["high"], True) if False else None
        self.assertLessEqual(small["low"], small["rate"])
        self.assertGreaterEqual(small["high"], small["rate"])
        self.assertLess(large["high"] - large["low"], small["high"] - small["low"])

    def test_invalid_inputs_are_refused(self):
        for successes, total in ((1, 0), (-1, 5), (6, 5)):
            with self.assertRaises(ValueError):
                wilson_interval(successes, total)


class PairedTests(unittest.TestCase):
    def test_all_gains_give_the_full_difference_with_a_conservative_bound(self):
        result = paired_difference([False, False, False, False], [True, True, True, True])
        self.assertEqual(result["gains"], 4)
        self.assertEqual(result["losses"], 0)
        self.assertEqual(result["difference_pp"], 100.0)
        # Clopper-Pearson for 4/4: the exact lower bound is ~0.40, so the interval stays wide
        self.assertAlmostEqual(result["discordant_gain_rate"], 1.0)
        self.assertAlmostEqual(result["exact_ci_low_pp"], 100.0 * (2 * 0.397 - 1), delta=5.0)
        self.assertEqual(result["exact_ci_high_pp"], 100.0)

    def test_no_discordant_pairs_carry_no_evidence(self):
        result = paired_difference([False, True], [False, True])
        self.assertEqual(result["discordant"], 0)
        self.assertIsNone(result["exact_ci_low_pp"])

    def test_mixed_pairs_are_symmetric(self):
        result = paired_difference([True, False, True, False], [False, True, False, True])
        self.assertEqual(result["gains"], 2)
        self.assertEqual(result["losses"], 2)
        self.assertEqual(result["difference_pp"], 0.0)
        # 2 of 4 discordant pairs cannot exclude a negative difference, nor a large positive one
        self.assertLessEqual(result["exact_ci_low_pp"], 0.0)
        self.assertGreaterEqual(result["exact_ci_high_pp"], 0.0)

    def test_invalid_schedule_is_refused(self):
        with self.assertRaises(ValueError):
            paired_difference([True], [True, False])


class PreRegistrationTests(unittest.TestCase):
    def test_more_resets_detect_smaller_effects(self):
        large = minimum_detectable_effect(64)
        self.assertIsNotNone(large["detectable_discordant_pairs"])
        self.assertLess(large["detectable_discordant_pairs"], 64)
        # eight resets cannot reach 80% power at alpha=0.05, so the helper must say so
        tiny = minimum_detectable_effect(8)
        self.assertIsNone(tiny["detectable_discordant_pairs"])
        self.assertIn("not detectable", tiny["note"])

    def test_detectable_pairs_are_within_bounds(self):
        for total in (4, 8, 20):
            record = minimum_detectable_effect(total)
            if record["detectable_discordant_pairs"] is not None:
                self.assertGreaterEqual(record["detectable_discordant_pairs"], 1)
                self.assertLessEqual(record["detectable_discordant_pairs"], total)

    def test_invalid_alternative_is_refused(self):
        with self.assertRaises(ValueError):
            minimum_detectable_effect(8, alternative=1.0)


class SummaryTests(unittest.TestCase):
    def test_gate_uses_the_pooled_lower_bound(self):
        arms = [{"queue": "q1", "home_success": {"successes": 1, "total": 4}},
                {"queue": "q2", "home_success": {"successes": 2, "total": 4}},
                {"queue": "q3", "home_success": {"successes": 1, "total": 4}}]
        low = confirmation_summary(arms, primary_endpoint=["home_success"], gate=.2)
        high = confirmation_summary([{"queue": "q1", "home_success": {"successes": 4, "total": 4}}],
                                    primary_endpoint=["home_success"], gate=.2)
        self.assertEqual(low["gate_result"], "FAIL")
        self.assertEqual(high["gate_result"], "PASS")
        self.assertEqual(low["pooled"]["successes"], 4)
        self.assertEqual(low["pooled"]["total"], 12)
