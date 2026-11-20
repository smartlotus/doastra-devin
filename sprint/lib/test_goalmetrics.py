"""Run from the repository root: python3 -B -m unittest sprint.lib.test_goalmetrics"""
import unittest

from sprint.lib import goalmetrics as gm


def row(kind, delta, success, final, yaw=1.0, valid=True):
    return {"kind": kind, "delta": list(delta), "success": success, "valid": valid,
            "final_dx": final[0], "final_dy": final[1], "final_yaw_error_deg": yaw}


class GoalMetricsTests(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(gm.classify(True, False), "follow")
        self.assertEqual(gm.classify(True, True), "both")
        self.assertEqual(gm.classify(False, True), "stale")
        self.assertEqual(gm.classify(False, False), "other")
        self.assertEqual(gm.classify(True, True, goal_displaced=False), "follow")

    def test_legacy_adapter(self):
        # Goal moved +40 mm in x; the block was left exactly on the home goal.
        flags = gm.so100_legacy_flags(row("target", (0.04, 0.0), False, (-0.04, 0.0)))
        self.assertEqual(flags[:2], (False, True))
        # Same endpoint but the yaw is outside tolerance: neither predicate holds.
        flags = gm.so100_legacy_flags(row("joint", (0.04, 0.0), False, (-0.04, 0.0), yaw=30.0))
        self.assertEqual(flags[:2], (False, False))
        # Object-only shift never displaces the goal.
        flags = gm.so100_legacy_flags(row("object", (0.04, 0.0), True, (0.001, 0.0)))
        self.assertEqual(flags[2], (0.0, 0.0))
        # A 10 mm shift leaves the two 15 mm tolerance discs overlapping.
        flags = gm.so100_legacy_flags(row("target", (0.01, 0.0), True, (-0.004, 0.0)))
        self.assertEqual(gm.classify(*flags[:2]), "both")

    def test_sprint_adapter(self):
        record = {"g": [32.0, 0.0], "endpoint": [1.0, -2.0], "valid": True,
                  "hit_current_first": True, "hit_home_first": True,
                  "hit_current_hold10": False, "hit_home_hold10": True,
                  "hit_current_final": False, "hit_home_final": True}
        self.assertEqual(gm.classify(*gm.sprint_flags(record, "first")[:2]), "both")
        self.assertEqual(gm.classify(*gm.sprint_flags(record)[:2]), "stale")
        self.assertEqual(gm.sprint_flags(record)[2:], ((32.0, 0.0), (1.0, -2.0)))
        with self.assertRaises(ValueError):
            gm.sprint_flags(record, "best")

    def test_decompose_keeps_invalid_out_of_denominator(self):
        rows = [row("target", (0.04, 0), False, (-0.04, 0)),
                row("target", (0.04, 0), True, (0.0, 0.0)),
                row("target", (0.04, 0), True, (0.0, 0.0), valid=False)]
        cell = gm.decompose(rows, gm.so100_legacy_flags, lambda r: r["kind"])["target"]
        self.assertEqual((cell["n"], cell["stale"], cell["follow"], cell["invalid"]), (2, 1, 1, 1))

    def test_tracking_gain_limits(self):
        shifts = [(0.02, 0.0), (-0.02, 0.0), (0.0, 0.04), (0.0, -0.04)]
        self.assertAlmostEqual(gm.tracking_gain([(g, g) for g in shifts]), 1.0)
        self.assertAlmostEqual(gm.tracking_gain([(g, (0.0, 0.0)) for g in shifts]), 0.0)
        biased = [(g, (g[0] + 0.005, g[1])) for g in shifts]
        self.assertAlmostEqual(gm.tracking_gain(biased, baseline=(0.005, 0.0)), 1.0)

    def test_statistics(self):
        self.assertAlmostEqual(gm.mcnemar_exact(52, 4), 1.1008055578187737e-11, places=20)
        self.assertEqual(gm.mcnemar_exact(0, 0), 1.0)
        lo, hi = gm.wilson(79, 100)
        self.assertAlmostEqual(lo, 0.7002, places=3)
        self.assertAlmostEqual(hi, 0.8583, places=3)
        a = [{"seed": i, "success": i < 3, "valid": True} for i in range(10)]
        b = [{"seed": i, "success": i < 6, "valid": True} for i in range(10)]
        out = gm.paired_contrast(a, b, key=lambda r: r["seed"])
        self.assertEqual((out["pairs"], out["gain"], out["loss"]), (10, 3, 0))


if __name__ == "__main__":
    unittest.main()
