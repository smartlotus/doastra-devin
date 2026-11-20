"""CPU tests for scripts/d1_release_retreat_scorer_20260929.py.

Every fixture is a synthetic episode built to isolate one classification, so a scorer that lumps the
cases together cannot pass. No GPU, no rollout, no D1 artifact is required except in the one
plumbing test, which skips when the closed run is absent.
"""
import importlib.util
from hashlib import sha256
import json
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth     # noqa: E402
from manipulation_lab.storage import digest                            # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "d1_scorer", str(LAB / "scripts/d1_release_retreat_scorer_20260929.py"))
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)

TASK = TaskSpec()
REST_Z = TASK.cube_half_size                              # cube lying on the table
HIGH_Z = TASK.cube_half_size + TASK.lift_height           # the endpoint's elevation floor
GOAL_XY = np.array([0.24, 0.06])
# The registered withdrawal term, met with margin, and a hover that deliberately fails only it.
WITHDRAWN_Z = REST_Z + TASK.retreat_distance + 0.015
HOVER_Z = REST_Z + 0.012


def xyz(offset=(0.0, 0.0), z=REST_Z):
    return np.array([GOAL_XY[0] + offset[0], GOAL_XY[1] + offset[1], z], dtype=float)


def carrying(offset=(0.0, 0.0), z=HIGH_Z):
    """Grasped and off the table: the lift the registered endpoint requires before any placement."""
    return {"object": xyz(offset, z), "ee": xyz(offset, z + 0.006), "fixed_contact": True,
            "moving_contact": True, "table_contact": False, "jaw_open": False}


def at_rest(offset=(0.0, 0.0), ee_offset=(0.0, 0.0), ee_z=HOVER_Z, **extra):
    """Released, supported and inside tolerance; only the withdrawal term varies with ``ee_z``."""
    state = {"object": xyz(offset, REST_Z), "ee": xyz(ee_offset, ee_z), "table_contact": True,
             "jaw_open": True, "fixed_contact": False, "moving_contact": False}
    state.update(extra)
    return state


def regrasp(offset=(0.0, 0.0)):
    """The jaws close on the cube again while the cube still sits on the table."""
    return {"object": xyz(offset, REST_Z), "ee": xyz(offset, REST_Z + 0.006), "table_contact": True,
            "jaw_open": False, "fixed_contact": True, "moving_contact": True}


def build_trace(steps, states):
    """states: one dict per recorded step; the tail repeats the last state up to ``steps``."""
    arrays = {key: np.zeros((steps + 1, 7)) for key in ("object_pose", "goal_pose", "ee_pose")}
    for key in ("linear_speed", "angular_speed"):
        arrays[key] = np.zeros(steps + 1)
    for key in ("fixed_contact", "moving_contact", "table_contact", "jaw_open"):
        arrays[key] = np.zeros(steps + 1, dtype=bool)
    arrays["observation.state"] = np.zeros((steps + 1, 6), dtype=np.float32)
    arrays["action"] = np.zeros((steps, 4))
    arrays["phase"] = np.array(["student_act"] * steps)
    arrays["time"] = np.arange(steps + 1) / TASK.control_hz
    for index, state in enumerate(states):
        arrays["object_pose"][index] = np.r_[state["object"], np.zeros(4)]
        arrays["goal_pose"][index] = np.r_[state.get("goal", xyz(z=REST_Z)), np.zeros(4)]
        arrays["ee_pose"][index] = np.r_[state["ee"], np.zeros(4)]
        arrays["linear_speed"][index] = state.get("linear", 0.0)
        arrays["angular_speed"][index] = state.get("angular", 0.0)
        for key in ("fixed_contact", "moving_contact", "table_contact", "jaw_open"):
            arrays[key][index] = bool(state.get(key, False))
    for index in range(len(states), steps + 1):
        for key in ("object_pose", "goal_pose", "ee_pose"):
            arrays[key][index] = arrays[key][index - 1]
        for key in ("linear_speed", "angular_speed", "fixed_contact", "moving_contact",
                    "table_contact", "jaw_open"):
            arrays[key][index] = arrays[key][index - 1]
    return arrays


def lifted_rows(steps, states):
    """Recompute the lab's own predicates over a fixture, so receipts are genuine, not assumed."""
    arrays = build_trace(steps, states)
    tracker = SuccessTracker(TASK)
    for index in range(1, steps + 1):
        tracker.update(Truth(**{name: arrays[name][index] for name in Truth.__dataclass_fields__}))
    return arrays, tracker


IDENTITY = {"purpose": "research", "train_step": 10000, "render": True, "spec": TASK.to_dict(),
            "conditions": [{"id": "home", "kind": "home", "delta": [0.0, 0.0]}],
            "checkpoint_path": None, "checkpoint_sha256": "x" * 64,
            "checkpoint_receipt_sha256": "y" * 64, "training_identity": "z" * 64,
            "max_seconds": 600, "source": "student_act", "action_transform": "t",
            "files": {}, "packages": {}, "runtime": {}, "gpu": {}}


class Fixture(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.run = self.root / "runs/evaluation/d1_test_home_001"
        (self.run / "episodes").mkdir(parents=True)

    def write_run(self, episodes):
        """episodes: list of (key, steps, states, receipt overrides)."""
        identity = dict(IDENTITY, checkpoint_path=str(self.run))
        identity_hash = digest(identity)
        jobs, seeds = [], []
        for position, (key, steps, states, overrides) in enumerate(episodes):
            directory = self.run / "episodes" / key
            directory.mkdir(parents=True)
            arrays, tracker = lifted_rows(steps, states)
            np.savez(directory / "trace.npz", **arrays)
            receipt = {"index": position, "key": key, "seed": 886000 + position,
                       "identity": identity_hash, "source": "student_act", "steps": steps,
                       "success": bool(tracker.success), "lifted": bool(tracker.lifted),
                       "termination": "success" if tracker.success else "timeout",
                       "condition": {"id": "home"}, "clipped_actions": 0, "error": None,
                       "trace_sha256": sha256((directory / "trace.npz").read_bytes()).hexdigest()}
            receipt.update(overrides)
            (directory / "episode.json").write_text(json.dumps(receipt), encoding="utf-8")
            jobs.append({"index": position, "seed": receipt["seed"], "condition": {"id": "home"}})
            seeds.append(receipt["seed"])
        manifest = {"identity": identity, "identity_hash": identity_hash, "jobs": jobs,
                    "seeds": seeds}
        (self.run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def score(self, key):
        manifest = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))
        return scorer.score_episode(self.run / "episodes" / key, manifest, TASK)

    def rewrite_trace(self, key, mutate):
        """Replace a fixture trace and re-sign its receipt, so guards below the checksum still fire."""
        path = self.run / "episodes" / key / "trace.npz"
        with np.load(path, allow_pickle=False) as blob:
            arrays = {name: blob[name] for name in blob.files}
        mutate(arrays)
        np.savez(path, **arrays)
        receipt_path = path.parent / "episode.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["trace_sha256"] = sha256(path.read_bytes()).hexdigest()
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")


class ClassificationTests(Fixture):
    def test_registered_success_satisfies_both_predicates(self):
        states = [carrying() for _ in range(7)] + [at_rest(ee_z=WITHDRAWN_Z) for _ in range(9)]
        self.write_run([("000", 16, states, {})])
        row = self.score("000")
        self.assertTrue(row["settled_registered"],
                        "7 lifted steps then 9 at-rest released steps past 45 mm must pass the endpoint")
        self.assertTrue(row["settled_retreat_free"])
        self.assertEqual(row["classification"], "SUCCESS")

    def test_hovering_release_is_retreat_free_only_and_metric_sensitive(self):
        states = [carrying() for _ in range(7)] + [at_rest() for _ in range(17)]
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertFalse(row["settled_registered"])
        self.assertTrue(row["settled_retreat_free"],
                        "the cube does stay placed, so only the withdrawal term separates the predicates")
        self.assertEqual(row["classification"], "METRIC_SENSITIVE_CANDIDATE")
        self.assertEqual(row["failing_conjuncts_at_opportunity"], ["retreat"])
        self.assertEqual(row["settled_rows_without_withdrawal"], 18)
        self.assertIsNone(row["break_row"])

    def test_immediate_recontact_is_behavioural_not_metric(self):
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(2)]
                  + [regrasp() for _ in range(14)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertFalse(row["settled_registered"])
        self.assertFalse(row["settled_retreat_free"])
        self.assertEqual(row["classification"], "BEHAVIOURAL_RECONTACT")
        self.assertEqual(row["opportunity_step"], 7)
        self.assertEqual(row["settled_rows_without_withdrawal"], 2)
        self.assertEqual(row["break_row"], 9)
        self.assertEqual(row["break_cause"], "released")
        self.assertEqual(row["recontact_lag_steps"], 2)

    def test_late_recontact_after_rest_is_metric_sensitive(self):
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(8)]
                  + [regrasp() for _ in range(8)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["classification"], "METRIC_SENSITIVE_CANDIDATE",
                        "rest for longer than the frozen evidence window before any recontact is the "
                        "endpoint's fault, not the behaviour's")
        self.assertEqual(row["recontact_lag_steps"], 8)
        self.assertEqual(row["settled_rows_without_withdrawal"], 8)

    def test_recontact_at_the_fourth_step_is_still_behavioural(self):
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(4)]
                  + [regrasp() for _ in range(12)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["settled_rows_without_withdrawal"], 4)
        self.assertEqual(row["classification"], "BEHAVIOURAL_RECONTACT",
                         "four settled rows is short of the endpoint's own five, so the returning "
                         "gripper is what stopped the clock")

    def test_recontact_only_after_the_endpoint_window_is_metric_sensitive(self):
        """The blame boundary is the endpoint's stability requirement, not a second tunable window."""
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(5)]
                  + [regrasp() for _ in range(11)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["settled_rows_without_withdrawal"], 5)
        self.assertEqual(row["classification"], "METRIC_SENSITIVE_CANDIDATE")
        self.assertEqual(row["recontact_lag_steps"], 5)

    def test_cube_shaken_but_still_placed_is_disturbed_not_blamed(self):
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(2)]
                  + [at_rest(linear=0.09) for _ in range(14)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["classification"], "DISTURBED_NOT_QUIET")
        self.assertEqual(row["break_cause"], "stable")
        self.assertEqual(row["settled_rows_without_withdrawal"], 2)
        self.assertIsNone(row["recontact_lag_steps"])

    def test_trace_ending_inside_the_conjunction_is_reported_as_undetermined(self):
        """A short recording must not be laundered into either blame."""
        states = [carrying() for _ in range(7)] + [at_rest() for _ in range(3)]
        self.write_run([("000", 10, states, {})])
        row = self.score("000")
        self.assertEqual(row["classification"], "UNDETERMINED_BREAK")
        self.assertEqual(row["break_cause"], "trace_ended_inside_the_conjunction")
        self.assertEqual(row["settled_rows_without_withdrawal"], 4)

    def test_cube_drifting_out_of_tolerance_is_placement_not_sustained(self):
        states = ([carrying() for _ in range(7)]
                  + [at_rest(ee_z=WITHDRAWN_Z) for _ in range(2)]
                  + [at_rest(offset=(0.006, 0.0), ee_z=WITHDRAWN_Z),
                     at_rest(offset=(0.013, 0.0), ee_z=WITHDRAWN_Z)])
        states += [at_rest(offset=(0.030, 0.0), ee_z=WITHDRAWN_Z) for _ in range(11)]
        self.write_run([("000", 21, states, {})])
        row = self.score("000")
        self.assertFalse(row["settled_registered"])
        self.assertFalse(row["settled_retreat_free"])
        self.assertEqual(row["classification"], "PLACEMENT_NOT_SUSTAINED")
        self.assertEqual(row["break_cause"], "planar")
        self.assertEqual(row["run_count"], 1)
        self.assertIsNone(row["recontact_lag_steps"])

    def test_lift_without_proximity_is_no_opportunity(self):
        states = ([carrying() for _ in range(7)]
                  + [at_rest(offset=(0.09, 0.0), ee_z=WITHDRAWN_Z) for _ in range(13)])
        self.write_run([("000", 20, states, {})])
        row = self.score("000")
        self.assertIsNone(row["opportunity_step"])
        self.assertEqual(row["classification"], "NO_OPPORTUNITY")
        self.assertFalse(row["settled_retreat_free"])
        self.assertEqual(row["failing_conjuncts_at_opportunity"], [])

    def test_moving_cube_is_not_at_rest_and_gives_no_opportunity(self):
        states = ([carrying() for _ in range(7)]
                  + [at_rest(ee_z=WITHDRAWN_Z, linear=0.09) for _ in range(13)])
        self.write_run([("000", 20, states, {})])
        row = self.score("000")
        self.assertEqual(row["classification"], "NO_OPPORTUNITY",
                         "a fast-moving cube inside tolerance is not a placement opportunity")
        self.assertIsNone(row["opportunity_step"])

    def test_a_later_stretch_held_decides_the_blame_not_the_first_attempt(self):
        """The endpoint asks whether a placement was ever held, so coding only the first attempt is wrong.

        This is the fixture that reversed the D1 bottleneck reading: the first release is knocked away
        after two rows, but the second release is placed, released and quiet for a full endpoint window
        with the gripper still only a hover away. Reading the first attempt alone calls it behaviour.
        """
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(2)]
                  + [regrasp() for _ in range(3)] + [at_rest() for _ in range(8)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["run_count"], 2)
        self.assertEqual(row["first_run_rows"], 2)
        self.assertEqual(row["best_run_rows"], 13)
        self.assertEqual(row["classification"], "METRIC_SENSITIVE_CANDIDATE")
        self.assertTrue(row["settled_retreat_free"])
        self.assertTrue(row["censored_at_trace_end"],
                        "the recording stops while the cube is still placed, which must be visible")
        self.assertIsNone(row["recontact_lag_steps"],
                          "the lag is measured after the best stretch; the earlier knock-down is in "
                          "run_count and first_run_rows, not here")

    def test_neither_stretch_held_and_the_last_one_breaks_on_contact_is_behavioural(self):
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(2)]
                  + [regrasp() for _ in range(4)] + [at_rest() for _ in range(3)]
                  + [regrasp() for _ in range(8)])
        self.write_run([("000", 24, states, {})])
        row = self.score("000")
        self.assertEqual(row["run_count"], 2)
        self.assertEqual(row["best_run_start"], 13)
        self.assertEqual(row["best_run_rows"], 3)
        self.assertEqual(row["classification"], "BEHAVIOURAL_RECONTACT")
        self.assertEqual(row["break_cause"], "released")
        self.assertEqual(row["recontact_lag_steps"], 3)

    def test_a_knock_down_during_regrasp_is_behavioural_not_a_placement_loss(self):
        """Precedence is a decision, so it is pinned: contact and tolerance failing in the same row
        belongs to the behaviour, because the returning gripper is what moved the cube."""
        states = ([carrying() for _ in range(7)] + [at_rest() for _ in range(3)]
                  + [regrasp(offset=(0.030, 0.0)) for _ in range(10)])
        self.write_run([("000", 20, states, {})])
        row = self.score("000")
        self.assertEqual(row["break_row"], 10)
        self.assertEqual(row["break_cause"], "planar+released")
        self.assertEqual(row["classification"], "BEHAVIOURAL_RECONTACT")

    def test_never_lifted_release_gives_no_opportunity(self):
        """An endpoint that requires a prior lift must not score a cube placed from a resting grasp."""
        states = ([carrying(z=REST_Z - 0.001) for _ in range(7)]
                  + [at_rest(ee_z=WITHDRAWN_Z) for _ in range(13)])
        self.write_run([("000", 20, states, {})])
        row = self.score("000")
        self.assertFalse(row["receipt_lifted"])
        self.assertIsNone(row["opportunity_step"])
        self.assertEqual(row["classification"], "NO_OPPORTUNITY")


class IntegrityTests(Fixture):
    def base(self):
        """A released cube that stays at rest under a hovering gripper: an authentic failed episode."""
        return 12, [carrying() for _ in range(6)] + [at_rest() for _ in range(6)]

    def test_tampered_trace_checksum_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        path = self.run / "episodes/000/trace.npz"
        path.write_bytes(path.read_bytes() + b"\x00")
        manifest = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(scorer.IntegrityError, "checksum"):
            scorer.score_episode(self.run / "episodes" / "000", manifest, TASK)

    def test_receipt_claiming_a_success_the_trace_does_not_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {"success": True})])
        with self.assertRaisesRegex(scorer.IntegrityError, "recomputed predicate"):
            self.score("000")

    def test_receipt_claiming_a_lift_the_trace_does_not_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {"lifted": False})])
        with self.assertRaisesRegex(scorer.IntegrityError, "recomputed predicate"):
            self.score("000")

    def test_foreign_episode_identity_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        path = self.run / "episodes/000/episode.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["identity"] = "n" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
        manifest = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(scorer.IntegrityError, "identity drift"):
            scorer.score_episode(self.run / "episodes" / "000", manifest, TASK)

    def test_manifest_with_a_forged_identity_hash_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        path = self.run / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["identity_hash"] = digest(dict(manifest["identity"], train_step=9999))
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(scorer.IntegrityError, "manifest checksum"):
            scorer.score_run(self.run)

    def test_missing_or_extra_episode_directory_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {}), ("001", steps, states, {})])
        shutil.rmtree(self.run / "episodes" / "001")
        with self.assertRaisesRegex(scorer.IntegrityError, "episode set differs"):
            scorer.score_run(self.run)

    def test_time_base_must_match_control_hz(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        self.rewrite_trace("000", lambda arrays: arrays.__setitem__("time", arrays["time"] * 2))
        with self.assertRaisesRegex(scorer.IntegrityError, "time base"):
            self.score("000")

    def test_trace_missing_a_predicate_input_is_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        self.rewrite_trace("000", lambda arrays: arrays.pop("jaw_open"))
        with self.assertRaisesRegex(scorer.IntegrityError, "schema"):
            self.score("000")

    def test_trace_rows_disagreeing_with_the_receipt_step_count_are_refused(self):
        """A re-signed but resized trace is the realistic corruption: the checksum passes, the geometry lies."""
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        self.rewrite_trace("000", lambda arrays: arrays.__setitem__(
            "action", np.vstack([arrays["action"], arrays["action"][-1:]])))
        with self.assertRaisesRegex(scorer.IntegrityError, "shape"):
            self.score("000")

    def test_observation_rows_disagreeing_with_the_receipt_step_count_are_refused(self):
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        self.rewrite_trace("000", lambda arrays: arrays.__setitem__(
            "observation.state", arrays["observation.state"][:-1]))
        with self.assertRaisesRegex(scorer.IntegrityError, "shape"):
            self.score("000")

    def test_run_bound_to_a_different_checkpoint_or_learner_is_refused(self):
        """The study compares frozen policies, so a foreign run must not be silently accepted."""
        steps, states = self.base()
        self.write_run([("000", steps, states, {})])
        self.assertEqual(scorer.score_run(self.run, expected_checkpoint=str(self.run),
                                          expected_training_identity="z" * 64)["evaluation_run"],
                         self.run.name)
        with self.assertRaisesRegex(scorer.IntegrityError, "checkpoint identity"):
            scorer.score_run(self.run, expected_checkpoint=str(self.root / "other_policy"))
        with self.assertRaisesRegex(scorer.IntegrityError, "training identity"):
            scorer.score_run(self.run, expected_training_identity="q" * 64)


class SummaryTests(Fixture):
    def test_pooled_counts_and_per_policy_grouping_stay_separate(self):
        metric = [carrying() for _ in range(7)] + [at_rest() for _ in range(17)]
        behavioural = ([carrying() for _ in range(7)] + [at_rest() for _ in range(2)]
                       + [regrasp() for _ in range(14)])
        self.write_run([("000", 24, metric, {}), ("001", 24, behavioural, {})])
        result = scorer.score_run(self.run)
        summary = scorer.summarise([result])
        self.assertEqual(summary["pooled_episode_opportunities"], 2)
        self.assertEqual(summary["behavioural_recontact"], 1)
        self.assertEqual(summary["metric_sensitive"], 1)
        self.assertEqual(summary["cluster_unit"], "policy")
        self.assertEqual(len(summary["policies"]), 1)
        policy = summary["policies"][result["evaluation_run"]]
        self.assertEqual(policy["episodes"], 2)
        self.assertEqual(policy["settled_registered"], 0)
        self.assertEqual(policy["settled_retreat_free"], 1)
        self.assertEqual(policy["classification_counts"]["BEHAVIOURAL_RECONTACT"], 1)
        self.assertEqual(policy["reset_seeds"], [886000, 886001])

    def test_successes_and_no_opportunity_episodes_are_not_counted_as_opportunities(self):
        success = [carrying() for _ in range(7)] + [at_rest(ee_z=WITHDRAWN_Z) for _ in range(9)]
        far = [carrying() for _ in range(7)] + [at_rest(offset=(0.09, 0.0)) for _ in range(9)]
        self.write_run([("000", 16, success, {}), ("001", 16, far, {})])
        result = scorer.score_run(self.run)
        summary = scorer.summarise([result])
        self.assertEqual(summary["pooled_episode_opportunities"], 0)
        self.assertEqual(summary["policies"][result["evaluation_run"]]["settled_registered"], 1)

    def test_roll_up_declares_every_class_so_none_can_be_dropped_silently(self):
        states = [carrying() for _ in range(7)] + [at_rest() for _ in range(17)]
        self.write_run([("000", 24, states, {})])
        policy = scorer.summarise([scorer.score_run(self.run)])["policies"][self.run.name]
        self.assertEqual(set(policy["classification_counts"]),
                         {name for name in scorer.CLASSIFICATIONS
                          if name not in ("SUCCESS", "NO_OPPORTUNITY")})

    def test_a_classification_outside_the_vocabulary_is_refused_not_pooled(self):
        states = [carrying() for _ in range(7)] + [at_rest() for _ in range(17)]
        self.write_run([("000", 24, states, {})])
        result = scorer.score_run(self.run)
        result["episodes"][0]["classification"] = "PROBABLY_FINE"
        with self.assertRaisesRegex(scorer.IntegrityError, "unknown classification"):
            scorer.summarise([result])

    def test_instrument_constants_are_declared_in_every_result(self):
        states = [carrying() for _ in range(6)] + [at_rest(ee_z=WITHDRAWN_Z) for _ in range(6)]
        self.write_run([("000", 12, states, {})])
        result = scorer.score_run(self.run)
        self.assertEqual(result["schema_version"], scorer.SCHEMA_VERSION)
        constants = result["constants"]
        self.assertEqual(constants["stable_steps_required"], 5)
        self.assertEqual(constants["stable_seconds"], TASK.stable_seconds)
        self.assertEqual(constants["classifications"], list(scorer.CLASSIFICATIONS))
        self.assertEqual(constants["retreat_distance_m"], TASK.retreat_distance)
        self.assertEqual(constants["place_tolerance_m"], TASK.place_tolerance)
        self.assertNotIn("recontact_window_steps", constants)
        self.assertEqual(result["reset_seeds"], [886000])
        self.assertEqual(result["train_step"], 10000)


@unittest.skipUnless((LAB / "runs/evaluation").is_dir(),
                     "no evaluation cohort is present on this machine")
class RealCohortPlumbingTests(unittest.TestCase):
    """Code path over the closed D1 cohort. The confirmatory reading is registered on fresh seeds."""

    def setUp(self):
        self.directories = sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001"))

    def test_the_five_closed_runs_score_without_integrity_errors(self):
        if len(self.directories) != 5:
            self.skipTest(f"expected the five closed D1 home runs, found {len(self.directories)}")
        results = [scorer.score_run(directory) for directory in self.directories]
        summary = scorer.summarise(results)
        episodes = [row for result in results for row in result["episodes"]]
        self.assertEqual(len(episodes), 20)
        self.assertEqual(len(summary["policies"]), 5)
        self.assertEqual(summary["pooled_episode_opportunities"], 5)
        self.assertEqual(summary["behavioural_recontact"], 1)
        self.assertEqual(summary["metric_sensitive"], 4)
        self.assertEqual(sum(1 for row in episodes if row["settled_registered"]), 1)
        self.assertEqual(sum(1 for row in episodes if row["settled_retreat_free"]), 5)
        self.assertEqual(sum(1 for row in episodes if row["run_count"] == 0), 14)
        self.assertEqual(sum(1 for row in episodes if not row["receipt_lifted"]), 10)
        self.assertTrue(all(row["settled_registered"] for row in episodes
                            if row["classification"] == "SUCCESS"))

    def test_the_closed_cohort_blame_split_is_per_policy_and_not_unanimous(self):
        """One policy's three near-miss placements are what overturned the first-opportunity reading."""
        if len(self.directories) != 5:
            self.skipTest("expected the five closed D1 home runs")
        results = {row["evaluation_run"]: row for row in map(scorer.score_run, self.directories)}
        eighty_eleven = results["d1_d1_pool1_seed881011_home_20260928_001"]["episodes"]
        self.assertEqual([row["classification"] for row in eighty_eleven],
                         ["BEHAVIOURAL_RECONTACT", "METRIC_SENSITIVE_CANDIDATE",
                          "METRIC_SENSITIVE_CANDIDATE", "METRIC_SENSITIVE_CANDIDATE"])
        self.assertEqual([row["best_run_rows"] for row in eighty_eleven], [3, 6, 10, 5])
        self.assertEqual([row["withdrawal_rows_best"] for row in eighty_eleven], [0, 0, 0, 0])
        self.assertEqual([row["censored_at_trace_end"] for row in eighty_eleven],
                         [False, True, True, False])
        # every one of these held the placement with the gripper only a few millimetres from the cube
        self.assertTrue(all(row["closest_object_ee_gap_mm_in_best_run"] < 10.0
                            for row in eighty_eleven))
        for name in ("d1_d1_pool1_seed881021_home_20260928_001",
                     "d1_d1_pool2_seed882031_home_20260928_001"):
            self.assertEqual(sum(1 for row in results[name]["episodes"] if row["run_count"]), 0,
                             f"{name} never produced a single placement row after a lift")
        retreat = results["d1_d1_pool2_seed882051_home_20260928_001"]["episodes"][-1]
        self.assertEqual(retreat["classification"], "METRIC_SENSITIVE_CANDIDATE")
        self.assertEqual(retreat["best_run_rows"], 9)
        self.assertEqual(retreat["withdrawal_rows_best"], 4,
                         "it pulled back to about half the required distance and held 0.9 s, still short")

    def test_the_registered_predicate_is_reproduced_by_two_independent_formulations(self):
        """The run-based scorer must equal the lab's online tracker on every real episode.

        ``settled_registered`` is computed from boolean masks over the whole trace; ``receipt_success``
        is the tracker's step-by-step record. Agreement on real artifacts is what licenses reading the
        two predicates as the same endpoint with one term removed.
        """
        if len(self.directories) != 5:
            self.skipTest("expected the five closed D1 home runs")
        rows = [row for directory in self.directories
                for row in scorer.score_run(directory)["episodes"]]
        self.assertEqual(len(rows), 20)
        for row in rows:
            self.assertEqual(row["settled_registered"], row["receipt_success"], row["episode_key"])
            if row["settled_registered"]:
                self.assertTrue(row["settled_retreat_free"],
                                "dropping a conjunct from the endpoint cannot turn a pass into a fail")


if __name__ == "__main__":
    unittest.main()
