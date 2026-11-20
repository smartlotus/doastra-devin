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


def sprint_row(arm, seed, kind, g, shift, reset, current=(False, False, False),
               home=(False, False, False), endpoint=(0.0, 0.0), platform="gym_pusht",
               policy="dp", valid=True):
    record = {"platform": platform, "run_id": "r", "git_sha": "abc", "policy_id": policy,
              "arm": arm, "train_seed": seed, "kind": kind, "g": list(g),
              "object_shift": list(shift), "reset_seed": reset, "valid": valid, "horizon": 300,
              "endpoint": list(endpoint), "wall_s": 1.0,
              "t_first_current": 5 if current[0] else None,
              "t_first_home": 7 if home[0] else None}
    for name, value in zip(gm.CRITERIA, current):
        record[f"hit_current_{name}"] = value
    for name, value in zip(gm.CRITERIA, home):
        record[f"hit_home_{name}"] = value
    return record


def blind_policy_rows(arm="base", seed=None, follow_every=0, n=20, platform="gym_pusht", policy="dp"):
    """Home success 80%; under a 64-unit goal shift the block stays at the home goal."""
    hit, miss = (True, True, True), (False, False, False)
    rows = []
    for i in range(n):
        ok = i < round(0.8 * n)
        rows.append(sprint_row(arm, seed, "home", (0, 0), (0, 0), i, hit if ok else miss,
                               hit if ok else miss, platform=platform, policy=policy))
        follows = bool(follow_every) and i % follow_every == 0
        rows.append(sprint_row(arm, seed, "goal", (64, 0), (0, 0), i,
                               hit if follows else miss, miss if follows else (hit if ok else miss),
                               endpoint=(64.0, 0.0) if follows else (0.0, 0.0),
                               platform=platform, policy=policy))
    return rows


class SprintSchemaAndGateTests(unittest.TestCase):
    def test_row_schema(self):
        good = sprint_row("base", None, "goal", (64, 0), (0, 0), 1)
        self.assertEqual(gm.row_errors(good), [])
        self.assertIn("kind does not match g/object_shift",
                      gm.row_errors(dict(good, kind="joint")))
        self.assertTrue(gm.row_errors(dict(good, hit_current_hold10=True)))
        self.assertIn("t_first_home", gm.row_errors(dict(good, t_first_home=3)))
        self.assertIn("valid", gm.row_errors({k: v for k, v in good.items() if k != "valid"}))

    def test_pairing(self):
        rows = blind_policy_rows("CTRL", 1) + blind_policy_rows("EQ", 1)
        self.assertEqual(gm.pairing_errors(rows), [])
        self.assertTrue(gm.pairing_errors(rows[:-1]))
        self.assertTrue(gm.pairing_errors(rows + [rows[0]]))

    def test_summary_and_diagnosis_gate(self):
        summary = gm.standard_summary(blind_policy_rows())
        self.assertEqual(gm.max_shift(summary, "gym_pusht"), 64.0)
        self.assertIsNone(gm.max_shift(summary, "gym_pusht", "joint"))
        self.assertEqual(gm.primary_criterion(summary, [("gym_pusht", "dp", "base", None)]), "hold10")
        gate = gm.gate_diagnosis(summary, "gym_pusht", 64.0, "hold10")
        self.assertEqual(gate["overall"], "PASS")
        self.assertEqual(gate["policies"]["dp"]["follow"], 0.0)
        tracking = gm.standard_summary(blind_policy_rows(follow_every=2))
        self.assertEqual(gm.gate_diagnosis(tracking, "gym_pusht", 64.0, "hold10")["overall"], "FAIL")
        mixed = gm.standard_summary(blind_policy_rows() + blind_policy_rows(follow_every=2, policy="vq"))
        self.assertEqual(gm.gate_diagnosis(mixed, "gym_pusht", 64.0, "hold10")["overall"], "FAIL")
        self.assertEqual(gm.gate_diagnosis(mixed, "gym_pusht", 64.0, "hold10", primary="dp")["overall"], "PASS")
        self.assertEqual(gm.gate_diagnosis(mixed, "gym_pusht", 64.0, "hold10", primary="x")["overall"], "MISSING")

    def test_baseline_and_remedy_gates(self):
        rows = []
        for seed in (1, 2, 3):
            rows += blind_policy_rows("ACT-ABS-HOME", seed, platform="so100_mujoco", policy="ACT")
            rows += blind_policy_rows("ACT-ABS-DIV", seed, follow_every=2,
                                      platform="so100_mujoco", policy="ACT")
        summary = gm.standard_summary(rows)
        self.assertEqual(gm.gate_g2(summary)["overall"], "PASS")
        gate = gm.gate_g3(summary, "so100_mujoco", "ACT", "ACT-ABS-HOME", "ACT-ABS-DIV", 64.0, "hold10")
        self.assertEqual(gate["overall"], "EFFECTIVE")
        self.assertAlmostEqual(gate["mean_follow_diff"], 0.5)
        none = gm.gate_g3(summary, "so100_mujoco", "ACT", "ACT-ABS-HOME", "ACT-ABS-HOME", 64.0, "hold10")
        self.assertEqual(none["overall"], "NONE")


if __name__ == "__main__":
    unittest.main()
