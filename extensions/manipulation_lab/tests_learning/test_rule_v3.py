"""D1 deep-band selection rule (rule v3) tests.

Frozen for the D1 arm (plans/20260928_d1_deepline/D1_PREREGISTRATION.md):
accept a candidate only when its 1000-update window mean is <= 0.31; the
0.31-0.38 boundary zone requires a SECOND independent window (updates
1751-2000 of the same run) also <= 0.31; above 0.38 discard. Calibrated on
all known endpoints: learn-mode windows <= 0.3007, failed windows >= 0.3327.
"""
import unittest

from manipulation_lab import adjudication as adj


class RuleV3Tests(unittest.TestCase):
    def test_deep_window_accepts_without_second_check(self):
        self.assertEqual(adj.rule_v3_verdict(0.2050), {"verdict": "accept", "second_window_required": False})
        self.assertEqual(adj.rule_v3_verdict(0.3007), {"verdict": "accept", "second_window_required": False})
        self.assertEqual(adj.rule_v3_verdict(0.31), {"verdict": "accept", "second_window_required": False})

    def test_boundary_zone_requires_second_window(self):
        self.assertEqual(adj.rule_v3_verdict(0.3327), {"verdict": "pending_second_window",
                                                       "second_window_required": True})
        self.assertEqual(adj.rule_v3_verdict(0.3757), {"verdict": "pending_second_window",
                                                       "second_window_required": True})

    def test_above_038_discards(self):
        self.assertEqual(adj.rule_v3_verdict(0.3914), {"verdict": "discard", "second_window_required": False})
        self.assertEqual(adj.rule_v3_verdict(0.5190), {"verdict": "discard", "second_window_required": False})

    def test_second_window_decision(self):
        self.assertEqual(adj.rule_v3_second_window(0.2950), "accept")
        self.assertEqual(adj.rule_v3_second_window(0.31), "accept")
        self.assertEqual(adj.rule_v3_second_window(0.3327), "discard")

    def test_boundary_floor_is_exactly_031(self):
        self.assertEqual(adj.rule_v3_verdict(0.3100001)["verdict"], "pending_second_window")

    def test_unknown_window_refused(self):
        with self.assertRaises(ValueError):
            adj.rule_v3_verdict(None)


if __name__ == "__main__":
    unittest.main()
