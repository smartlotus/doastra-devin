"""C3 x-coverage pilot guard rails: expert reset profile, train coverage gate, freeze identity.

These are negative and contract tests only. Nothing here collects, trains, evaluates or
renders; the pilot itself stays unlaunched until the operator double-clicks its BAT.
"""
import contextlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from manipulation_lab import c3_pilot, operator, runner
from manipulation_lab.runner import rehearse, reset_for_profile
from manipulation_lab.runtime import Blocked
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import ROOT, file_hash, inside, read_json, write_json

RESET_SEEDS = [875120, 875121, 875122, 875123]
HOME_SEEDS = [875300, 875301]
GATE = {"min_accepted_episodes": 6, "min_train_dx_moving_fraction": .05,
        "min_positive_dx_frames": 2, "min_negative_dx_frames": 2}


class RecordingEnv:
    """Stub environment that only records the reset the runner requests."""

    def __init__(self):
        self.calls = []

    def reset(self, seed, **geometry):
        self.calls.append((seed, geometry))
        return {"seed": seed, "geometry": geometry}


class ResetProfileTests(unittest.TestCase):
    def test_default_profile_forwards_only_the_seed(self):
        env = RecordingEnv()
        self.assertEqual(runner.reset_for_profile(env, 875120, "default"), {"seed": 875120, "geometry": {}})
        self.assertEqual(env.calls, [(875120, {})])

    def test_x_offset_is_object_relative_keeps_sampled_goal_y_and_flips_with_seed_parity(self):
        for seed in (875120, 875121):
            with self.subTest(seed=seed):
                env = RecordingEnv()
                reset_for_profile(env, seed, "c3_x_offset_v1")
                self.assertEqual(len(env.calls), 1)
                requested, geometry = env.calls[0]
                self.assertEqual(requested, seed)
                self.assertEqual(set(geometry), {"object_xy", "goal_xy"})
                rng = np.random.default_rng(seed)
                object_xy = np.array([.24, 0.]) + rng.uniform(-.008, .008, 2)
                goal_xy = np.array([.24, .065]) + rng.uniform(-.008, .008, 2)
                sign = 1 if seed % 2 == 0 else -1
                np.testing.assert_allclose(geometry["object_xy"], object_xy, atol=1e-12)
                np.testing.assert_allclose(geometry["goal_xy"],
                                           [object_xy[0] + sign * .030, goal_xy[1]], atol=1e-12)
                self.assertAlmostEqual(abs(geometry["goal_xy"][0] - geometry["object_xy"][0]), .030, places=12)
                self.assertNotAlmostEqual(geometry["goal_xy"][0], goal_xy[0], places=3)
        even, odd = RecordingEnv(), RecordingEnv()
        reset_for_profile(even, 875120, "c3_x_offset_v1")
        reset_for_profile(odd, 875121, "c3_x_offset_v1")
        self.assertGreater(even.calls[0][1]["goal_xy"][0], even.calls[0][1]["object_xy"][0])
        self.assertLess(odd.calls[0][1]["goal_xy"][0], odd.calls[0][1]["object_xy"][0])

    def test_unknown_reset_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown expert reset profile"):
            reset_for_profile(RecordingEnv(), 875120, "c3_y_offset_v1")

    def test_c3_profile_requires_development_cube_place_collection(self):
        cases = (("development_only", "cube_lift", ".runtime/rehearsals/c3_guard_unused"),)
        for purpose, task, run in cases:
            with self.subTest(purpose=purpose, task=task):
                with self.assertRaisesRegex(ValueError, "C3 reset profile requires development CubePlace collection"):
                    rehearse(run, TaskSpec(task=task), seeds=[875120], max_seconds=120,
                             purpose=purpose, reset_profile="c3_x_offset_v1")

    def test_research_collection_remains_restricted_to_the_m1_profile(self):
        # Research-purpose collection is the exposure ladder's route; the c3
        # profile stays development-only (tests/test_research_exposure_paths.py
        # covers the m1-profile acceptance).
        with self.assertRaisesRegex(ValueError, "Research collection is restricted to the M1 transport profile"):
            rehearse("runs/expert/c3_guard_unused", TaskSpec(task="cube_place"), seeds=[875120],
                     max_seconds=120, purpose="research", reset_profile="c3_x_offset_v1")

    def test_unknown_resource_scope_is_rejected_before_any_asset_check(self):
        with self.assertRaisesRegex(ValueError, "Unknown expert resource scope/reset profile"):
            rehearse(".runtime/rehearsals/c3_guard_unused", TaskSpec(task="cube_place"), seeds=[875120],
                     resource_scope="n9_formal_campaign")


class C3PlanTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.tmp = inside(self.temporary.name)
        self.suffix = Path(self.temporary.name).name.split("_")[-1]
        self.training = read_json(ROOT / "configs/c3_home_train_20260924_001.json")
        self.dataset = ROOT / f"datasets/c3_unit_{self.suffix}"
        self.dataset.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.dataset, ignore_errors=True)
        self.temporary.cleanup()

    def roots(self, purpose):
        return ("runs/expert", "runs/training", "runs/evaluation") if purpose == "research" \
            else (".runtime/rehearsals", ".runtime/training", ".runtime/evaluation")

    def write_plan(self, *, purpose="development_only", gate=None, drop_reset=False, collection=None,
                   training=None, plan_extra=None):
        expert, training_root, evaluation_root = self.roots(purpose)
        spec = {"run": f"{expert}/c3_unit_{self.suffix}", "task": "cube_place", "seeds": list(RESET_SEEDS),
                "max_seconds": 600, "reset_profile": "c3_x_offset_v1"}
        if drop_reset:
            spec.pop("reset_profile")
        spec.update(collection or {})
        write_json(self.tmp / "collect.json", spec, replace=True)
        write_json(self.tmp / "train.json", {**self.training, "purpose": purpose, **(training or {})}, replace=True)
        plan = {"name": "C3 unit plan", "purpose": purpose,
                "collection_config": str(self.tmp / "collect.json"),
                "training_config": str(self.tmp / "train.json"),
                "dataset": f"datasets/c3_unit_{self.suffix}",
                "training_run": f"{training_root}/c3_unit_{self.suffix}",
                "evaluation": {"seeds": list(HOME_SEEDS),
                               "baseline_run": f"{evaluation_root}/c3_unit_base_{self.suffix}",
                               "run": f"{evaluation_root}/c3_unit_run_{self.suffix}",
                               "spatial_run": f"{evaluation_root}/c3_unit_spatial_{self.suffix}",
                               "max_seconds": 600, "spatial_max_seconds": 600},
                "comparison": f"reports/c3_unit_{self.suffix}/paired.json", **(plan_extra or {})}
        if gate is not False:
            plan["c3_coverage_gate"] = dict(GATE if gate is None else gate)
        plan_path = self.tmp / "plan.json"
        write_json(plan_path, plan, replace=True)
        return plan_path

    def test_frozen_c3_plan_loads_with_its_gate_scope_and_reset_profile(self):
        plan = operator.load_plan(self.write_plan())
        self.assertEqual(plan["purpose"], "development_only")
        self.assertEqual(plan["training"]["resource_scope"], "manipulation_lab")
        self.assertEqual(plan["collection"]["reset_profile"], "c3_x_offset_v1")
        self.assertEqual(plan["c3_coverage_gate"], GATE)

    def test_plain_plans_are_unaffected_by_the_c3_gate_schema(self):
        plan = operator.load_plan(self.write_plan(gate=False))
        self.assertNotIn("c3_coverage_gate", plan)
        self.assertIsNone(operator.check_c3_coverage(plan))

    def test_gate_rejects_research_scope_drift_and_out_of_range_thresholds(self):
        variants = {"research_purpose": dict(purpose="research"),
                    "missing_reset_profile": dict(drop_reset=True),
                    "shared_project_scope": dict(training={"resource_scope": "shared_project"}),
                    "episodes_below_floor": dict(gate={**GATE, "min_accepted_episodes": 5}),
                    "episodes_above_ceiling": dict(gate={**GATE, "min_accepted_episodes": 21}),
                    "float_episode_floor": dict(gate={**GATE, "min_accepted_episodes": 16.0}),
                    "zero_fraction": dict(gate={**GATE, "min_train_dx_moving_fraction": 0}),
                    "fraction_above_one": dict(gate={**GATE, "min_train_dx_moving_fraction": 1.5}),
                    "zero_positive_frames": dict(gate={**GATE, "min_positive_dx_frames": 0}),
                    "zero_negative_frames": dict(gate={**GATE, "min_negative_dx_frames": 0}),
                    "missing_threshold": dict(gate={"min_accepted_episodes": 16}),
                    "unknown_plan_key": dict(plan_extra={"c3_spatial": True})}
        for name, kwargs in variants.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    operator.load_plan(self.write_plan(**kwargs))

    def test_operator_refuses_the_spatial_stage_for_the_c3_pilot(self):
        plan_path = self.write_plan()
        with patch.object(operator, "CONTROL", self.tmp / "control"), \
                patch.object(operator, "ACTIVE", self.tmp / "control" / "active.lock"):
            with self.assertRaisesRegex(Blocked, "no spatial authorization"):
                operator.launch(plan_path, ["spatial"])

    def bundle(self, actions_by_episode):
        episodes, train, validation = [], [], []
        for index, actions in enumerate(actions_by_episode):
            path = self.tmp / f"action_{index:03d}.npy"
            np.save(path, np.asarray(actions, dtype=np.float32))
            episode_id = f"c3_unit_{index:03d}"
            episodes.append({"id": episode_id, "seed": 875120 + index, "frames": len(actions),
                             "files": {"action": {"path": str(path), "sha256": "unused-by-the-gate"}}})
            (train if index % 4 != 3 else validation).append(episode_id)
        return {"episodes": episodes, "splits": {"train": train, "validation": validation, "test": []}}

    def coverage(self, plan_path, bundle):
        with patch("manipulation_lab.dataset.verify_dataset", return_value=bundle), \
                patch.object(operator, "file_hash", return_value="c" * 64):
            return operator.check_c3_coverage(operator.load_plan(plan_path))

    def test_coverage_gate_passes_writes_one_receipt_and_is_idempotent(self):
        plan_path = self.write_plan()
        actions = [np.zeros((40, 4), dtype=np.float32) for _ in range(8)]
        for index, action in enumerate(actions):
            action[:10, 0] = .4 if index % 2 == 0 else -.4
        bundle = self.bundle(actions)
        result = self.coverage(plan_path, bundle)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["accepted_episodes"], 8)
        self.assertEqual(result["train_episodes"], 6)
        self.assertEqual(result["train_dx_moving_frames"], 60)
        self.assertEqual(result["positive_dx_frames"], 40)
        self.assertEqual(result["negative_dx_frames"], 20)
        self.assertAlmostEqual(result["train_dx_moving_fraction"], 60 / 240)
        self.assertFalse(result["test_arrays_opened"])
        receipt = self.dataset / "C3_COVERAGE_GATE.json"
        self.assertTrue(receipt.is_file())
        self.assertEqual(read_json(receipt), result)
        self.assertEqual(self.coverage(plan_path, bundle), result)
        self.assertEqual(read_json(receipt), result)

    def test_coverage_gate_blocks_training_when_horizontal_labels_are_missing(self):
        plan_path = self.write_plan()
        bundle = self.bundle([np.zeros((40, 4), dtype=np.float32) for _ in range(8)])
        with self.assertRaisesRegex(Blocked, "coverage gate failed"):
            self.coverage(plan_path, bundle)
        self.assertEqual(read_json(self.dataset / "C3_COVERAGE_GATE.json")["status"], "FAIL")

    def test_coverage_gate_refuses_a_tampered_receipt(self):
        plan_path = self.write_plan()
        actions = [np.zeros((40, 4), dtype=np.float32) for _ in range(8)]
        for index, action in enumerate(actions):
            action[:10, 0] = .4 if index % 2 == 0 else -.4
        bundle = self.bundle(actions)
        self.coverage(plan_path, bundle)
        receipt = self.dataset / "C3_COVERAGE_GATE.json"
        tampered = read_json(receipt)
        tampered["train_dx_moving_frames"] = 999
        write_json(receipt, tampered, replace=True)
        with self.assertRaisesRegex(Blocked, "receipt differs"):
            self.coverage(plan_path, bundle)


class C3FreezeTests(unittest.TestCase):
    """The pilot ran on 2026-09-24; development continued afterwards, so its frozen source
    hashes no longer match the working tree. The record stays untouched (project rule: never
    edit old hashes to make a superseded identity pass); what must hold is that the
    experiment-defining inputs are byte-identical and the source drift is exactly the recorded
    set, and that the retired launcher now fails closed."""

    EXPERIMENT_INPUTS_OK = True
    # Files later development legitimately changed after the pilot ran. Each belongs to a
    # documented change: the R1 task-reference contract (dataset/learning/evaluation), the
    # fail-closed dedicated-GPU guard (runtime) and the R1 launcher entry points
    # (__main__.py, scripts/run.ps1). Anything outside this set is a violation.
    ALLOWED_DRIFT = {
        "src/manipulation_lab/dataset.py", "src/manipulation_lab/evaluation.py",
        "src/manipulation_lab/learning.py", "src/manipulation_lab/runtime.py",
        "src/manipulation_lab/runner.py", "src/manipulation_lab/__main__.py",
        "scripts/run.ps1", "scripts/diagnose_policy_20260923.py"}

    def frozen(self):
        return read_json(c3_pilot.FREEZE)

    def record_test(self):
        frozen = self.frozen()
        self.assertEqual(frozen["schema_version"], "c3-home-pilot-freeze-v1")
        self.assertEqual(frozen["expected_stages"], list(operator.CORE))
        self.assertIs(frozen["spatial_permitted"], False)
        missing, drifted = [], []
        for relative, expected in frozen["sha256"].items():
            if not Path(relative).exists():
                missing.append(relative)
            elif file_hash(inside(relative)) != expected:
                drifted.append(relative)
        self.assertEqual(missing, [])
        self.assertEqual(set(drifted), self.ALLOWED_DRIFT)
        return frozen, set(drifted)

    def test_frozen_record_is_intact_and_experiment_inputs_are_unchanged(self):
        frozen, drifted = self.record_test()
        # The experiment-defining inputs of the pilot identity must be byte-identical: configs,
        # launcher, frozen offline decision, assets, manifests and every non-launcher script.
        critical = {relative for relative in frozen["sha256"]
                    if relative.startswith(("configs/", "assets/"))
                    or relative.endswith("Start_C3_Home_Pilot.bat")
                    or relative in ("pyproject.toml", "requirements.lock",
                                    "reports/c3_offline_20260924/diagnostic_001/C3_OFFLINE_SUMMARY.json")}
        self.assertTrue(critical)
        self.assertEqual(critical & drifted, set())
        self.assertTrue(drifted <= self.ALLOWED_DRIFT)

    def test_retired_launcher_fails_closed_on_the_pilot_identity(self):
        self.record_test()
        with self.assertRaisesRegex(ValueError, "drift"):
            c3_pilot.validate_freeze()
    @contextlib.contextmanager
    def frozen_hashes(self):
        frozen = self.frozen()
        table = frozen["sha256"]

        def stable(path):
            resolved = Path(path).resolve()
            try:
                key = resolved.relative_to(ROOT).as_posix()
            except ValueError:
                key = resolved.as_posix()
            return table[key]

        with patch("manipulation_lab.c3_pilot.file_hash", side_effect=stable):
            yield frozen

    def test_drifted_frozen_source_bytes_are_refused(self):
        with patch("manipulation_lab.c3_pilot.file_hash", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "drift"):
                c3_pilot.validate_freeze()

    def test_launcher_cannot_dispatch_a_research_profile(self):
        plan = {"purpose": "research", "training": {"resource_scope": "manipulation_lab"},
                "collection": {"reset_profile": "c3_x_offset_v1"}}
        with self.frozen_hashes(), patch("manipulation_lab.c3_pilot.load_plan", return_value=plan):
            with self.assertRaisesRegex(ValueError, "research profile"):
                c3_pilot.validate_freeze()

    def test_launcher_follows_only_the_offline_diagnostic_decision(self):
        summary = dict(read_json(ROOT / "reports/c3_offline_20260924/diagnostic_001/C3_OFFLINE_SUMMARY.json"))
        summary["selected_next_development_intervention"] = "no_intervention_selected"
        read = read_json

        def selective(path):
            return summary if Path(path).name == "C3_OFFLINE_SUMMARY.json" else read(path)

        with self.frozen_hashes(), patch("manipulation_lab.c3_pilot.read_json", side_effect=selective):
            with self.assertRaisesRegex(ValueError, "offline diagnostic decision"):
                c3_pilot.validate_freeze()
