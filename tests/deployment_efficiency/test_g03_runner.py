"""CPU tests for the G03 runner's pure decision logic and adapters.

Covers: the P-EVAL-V2 condition->RC0 job mapping, the real-executor adapter's
receipt payload (with a fake backend), the conservative budget projection
(measured walls vs prefix-generation estimates), the staged quality stop
decision (ACT first, diffusion calibration window, projection stop), and the
authorization freeze binding the frozen protocol digest. No torch, no GPU,
no simulator.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g03_runner  # noqa: E402


def fixture_rows():
    return [{"id": "home", "kind": "home", "delta": [0.0, 0.0]},
            {"id": "joint_x_m020", "kind": "joint", "delta": [-0.02, 0.0]},
            {"id": "joint_x_p020", "kind": "joint", "delta": [0.02, 0.0]},
            {"id": "joint_y_m020", "kind": "joint", "delta": [0.0, -0.02]},
            {"id": "joint_y_p020", "kind": "joint", "delta": [0.0, 0.02]}]


def fixture_units(n_act=4, n_diff=4):
    units = []
    for i in range(n_act):
        units.append({"unit_id": f"act{i}", "model_id": "hist_act_a0",
                      "condition": "home", "reset_seed": 100 + i,
                      "inference_seed": 1000100 + i, "serving_variant": "act_a0"})
    for i in range(n_diff):
        units.append({"unit_id": f"diff{i}", "model_id": "hist_diffusion",
                      "condition": "home", "reset_seed": 100 + i,
                      "inference_seed": 1000100 + i, "serving_variant": "diffusion"})
    return units


class ConditionMappingTests(unittest.TestCase):
    def test_home_maps_to_home_kind(self):
        row = g03_runner.condition_row("home", fixture_rows())
        self.assertEqual(row["kind"], "home")
        self.assertEqual(row["delta"], [0.0, 0.0])

    def test_joint_conditions_keep_registered_deltas(self):
        row = g03_runner.condition_row("joint_x_m020", fixture_rows())
        self.assertEqual(row["kind"], "joint")
        self.assertEqual(row["delta"], [-0.02, 0.0])
        row = g03_runner.condition_row("joint_y_p020", fixture_rows())
        self.assertEqual(row["delta"], [0.0, 0.02])

    def test_build_job_matches_rc0_contract(self):
        unit = {"unit_id": "x", "model_id": "hist_act_a0", "condition": "joint_x_m020",
                "reset_seed": 20261002, "inference_seed": 11026002,
                "serving_variant": "act_a0"}
        job = g03_runner.build_job(unit, fixture_rows())
        self.assertEqual(job["variant"], "act_a0")
        self.assertEqual(job["seed"], 20261002)
        self.assertEqual(job["inference_seed"], 11026002)
        self.assertEqual(job["max_steps"], 1000)
        self.assertEqual(job["condition"]["kind"], "joint")


class FakeBackend:
    executor_kind = "fake"

    def __init__(self, rows):
        self.rows = rows
        self.jobs = []
        self.loaded = []

    def load(self, variant):
        self.loaded.append(variant)

    def episode(self, job, max_steps):
        self.jobs.append(job)
        timeout = job["seed"] % 2 == 0
        row = {"steps": 7, "success": not timeout, "initial_success": False,
               "valid": True, "timeout": timeout, "wall_s": 1.5,
               "final_dxy": 0.001 if not timeout else 0.2,
               "final_yaw_error_deg": 1.0, "latency_ms_p50": 12.0,
               "latency_ms_p95": 14.0}
        return row, None


class ExecutorAdapterTests(unittest.TestCase):
    def test_receipt_payload_and_job_mapping(self):
        backend = FakeBackend(fixture_rows())
        executor = g03_runner.RealPushtExecutor(backend, fixture_rows())
        unit = {"unit_id": "u1", "model_id": "hist_act_a0", "condition": "joint_x_m020",
                "reset_seed": 20261003, "inference_seed": 11026003,
                "serving_variant": "act_a0"}
        outcome = executor.run_episode(unit)
        self.assertEqual(executor.executor_kind, "real_mujoco_pusht")
        self.assertEqual(backend.jobs[0]["condition"]["kind"], "joint")
        self.assertEqual(backend.loaded, ["act_a0"])
        self.assertEqual(backend.jobs[0]["seed"], 20261003)
        self.assertTrue(outcome["success"])
        self.assertIsNone(outcome["failure_type"])
        self.assertEqual(outcome["steps"], 7)
        self.assertEqual(outcome["wall_s"], 1.5)
        self.assertIn("final_dxy", outcome)
        outcome2 = executor.run_episode(dict(unit, unit_id="u2", reset_seed=20261004,
                                             inference_seed=11026004))
        self.assertFalse(outcome2["success"])
        self.assertEqual(outcome2["failure_type"], "timeout")


class ProjectionTests(unittest.TestCase):
    def test_measured_walls_beat_prefix_estimates(self):
        units = fixture_units(n_act=2, n_diff=2)
        done = {"act0"}
        state = g03_runner.projection(units, done, {"hist_act_a0": [4.0, 6.0]},
                                      {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
                                      remaining_s=10000.0)
        self.assertEqual(state["per_model"]["hist_act_a0"]["source"], "measured_walls")
        self.assertEqual(state["per_model"]["hist_act_a0"]["avg_wall_s"], 5.0)
        self.assertEqual(state["per_model"]["hist_diffusion"]["source"],
                         "prefix_generation_latency")
        # 690 * (0.005 + 0.6/6) = 72.45 s per diffusion episode
        self.assertEqual(state["per_model"]["hist_diffusion"]["avg_wall_s"], 72.45)

    def test_feasible_and_infeasible(self):
        units = fixture_units(n_act=1, n_diff=0)
        state = g03_runner.projection(units, set(), {"hist_act_a0": [12.0]}, {}, 100.0,
                                      margin=1.0)
        self.assertTrue(state["feasible"])
        state = g03_runner.projection(units, set(), {"hist_act_a0": [12.0]}, {}, 1.0,
                                      margin=1.0)
        self.assertFalse(state["feasible"])


class StopDecisionTests(unittest.TestCase):
    def bodies(self, n_act, n_diff, wall=4.0):
        bodies = []
        for i in range(n_act):
            bodies.append({"unit_id": f"act{i}", "model_id": "hist_act_a0",
                           "wall_s": wall})
        for i in range(n_diff):
            bodies.append({"unit_id": f"diff{i}", "model_id": "hist_diffusion",
                           "wall_s": 70.0})
        return bodies

    def test_act_runs_first_and_is_gated_by_own_projection(self):
        units = fixture_units(n_act=4, n_diff=4)
        stop, state = g03_runner.quality_stop_decision(
            [], units, {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
            remaining_s=100000.0, total_units=len(units))
        self.assertFalse(stop)
        self.assertEqual(state["decision"], "CONTINUE_ACT_FIRST")
        # ACT alone never fits: hard stop even though diffusion is untouched
        stop, state = g03_runner.quality_stop_decision(
            [], units, {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
            remaining_s=1.0, total_units=len(units))
        self.assertTrue(stop)
        self.assertEqual(state["decision"], "STOP_ACT_INFEASIBLE")

    def test_diffusion_calibration_window_runs_before_projection(self):
        units = fixture_units(n_act=4, n_diff=4)
        bodies = self.bodies(4, 0)  # ACT complete, no diffusion walls yet
        stop, state = g03_runner.quality_stop_decision(
            bodies, units, {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
            remaining_s=1.0, total_units=len(units))
        self.assertFalse(stop)
        self.assertEqual(state["decision"], "CONTINUE_CALIBRATION")

    def test_budget_bound_continues_after_calibration_when_infeasible(self):
        units = fixture_units(n_act=4, n_diff=4)
        bodies = self.bodies(4, 2)  # calibration window (8) not full but walls exist
        stop, state = g03_runner.quality_stop_decision(
            bodies, units, {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
            remaining_s=1.0, total_units=len(units), calibration=2)
        self.assertFalse(stop)
        self.assertEqual(state["decision"], "CONTINUE_BUDGET_BOUND")
        self.assertFalse(state["feasible"])

    def test_continues_when_projection_feasible(self):
        units = fixture_units(n_act=4, n_diff=4)
        bodies = self.bodies(4, 2, wall=4.0)
        stop, state = g03_runner.quality_stop_decision(
            bodies, units, {"hist_act_a0": 12.0, "hist_diffusion": 600.0},
            remaining_s=100000.0, total_units=len(units), calibration=2)
        self.assertFalse(stop)
        self.assertEqual(state["decision"], "CONTINUE")


class AuthorizationFreezeTests(unittest.TestCase):
    def test_freeze_binds_frozen_digest_and_passes_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root, auth, digest = g03_runner.freeze_authorization(
                "unit-test", cap_hours=3.0, run_root=Path(tmp) / "run")
            stored = json.loads((Path(tmp) / "run" / "authorization.json")
                                .read_text(encoding="utf-8-sig"))
            from research.deployment_efficiency import protocol as protocol_mod
            self.assertEqual(stored["protocol_digest"],
                             protocol_mod.protocol_digest(
                                 protocol_mod.load_protocol(g03_runner.PROTOCOL_PATH)))
            self.assertEqual(digest, stored["protocol_digest"])
            self.assertEqual(stored["cap_hours"], 3.0)
            self.assertIn("evaluate-fixed-models", stored["authorized_actions"])


if __name__ == "__main__":
    unittest.main()
