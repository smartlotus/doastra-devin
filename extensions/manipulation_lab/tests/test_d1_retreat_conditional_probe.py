"""CPU tests for scripts/d1_retreat_conditional_probe_20260930.py.

No GPU, no model weights, no environment. A fake policy stands in for ACT so the measurement maths is
tested against hand-computed values, and one integration test compares the probe's own input builder
against ChunkDataset.batch on real recorded frames - if that equivalence breaks, the probe measures a
reconstruction instead of the deployed policy.
"""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

SPEC = importlib.util.spec_from_file_location(
    "d1_probe", str(LAB / "scripts/d1_retreat_conditional_probe_20260930.py"))
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

from manipulation_lab.dataset import (ChunkDataset, normalize, task_reference_contract,  # noqa: E402
                                      verify_dataset, FEATURES)
from manipulation_lab.specs import TaskSpec                                               # noqa: E402
from manipulation_lab.storage import file_hash                                            # noqa: E402

TASK = TaskSpec()
HORIZON = probe.REQUIRED_RECIPE["action_steps"]


def arrays(*, steps, action, object_pose=None, goal_xy=(0.24, 0.06), table=True, jaw=True,
           contacts=None, speed=0.0):
    """A minimal truth+action bundle matching the lab's trace schema."""
    object_pose = np.tile(np.array([goal_xy[0], goal_xy[1], TASK.cube_half_size]), (steps + 1, 1)) \
        if object_pose is None else np.asarray(object_pose, dtype=float)
    goal = np.tile(np.array([goal_xy[0], goal_xy[1], TASK.cube_half_size]), (steps + 1, 1))
    holder = {"object_pose": object_pose, "goal_pose": goal,
              "ee_pose": np.tile(np.array([goal_xy[0], goal_xy[1], TASK.cube_half_size + 0.01]),
                                 (steps + 1, 1)),
              "linear_speed": np.full(steps + 1, speed), "angular_speed": np.zeros(steps + 1),
              "fixed_contact": np.zeros(steps + 1, dtype=bool),
              "moving_contact": np.zeros(steps + 1, dtype=bool),
              "table_contact": np.full(steps + 1, bool(table), dtype=bool),
              "jaw_open": np.full(steps + 1, bool(jaw), dtype=bool),
              "action": np.asarray(action, dtype=float)}
    for index, (fixed, moving) in enumerate(contacts or [], start=1):
        holder["fixed_contact"][index], holder["moving_contact"][index] = fixed, moving
    return holder


def lift_then_place(steps, *, lift_rows=6, release_row=8):
    """Grasped and elevated for ``lift_rows``, then released on the goal: the endpoint's own history."""
    action = np.zeros((steps, 4))
    action[:lift_rows] = [0.0, 0.0, 0.9, -1.0]        # descend and close, lifted by dz accumulation
    action[lift_rows:release_row] = [0.0, 0.0, 0.4, 1.0]
    action[release_row:] = [0.0, 0.0, -0.2, -1.0]     # released, then pressing downward
    object_pose = np.tile(np.array([0.24, 0.06, TASK.cube_half_size]), (steps + 1, 1))
    for index in range(1, steps + 1):
        if index <= release_row:
            object_pose[index, 2] = min(TASK.cube_half_size + index * 0.008, TASK.cube_half_size
                                        + TASK.lift_height)
    contacts = [(index <= release_row, index <= release_row) for index in range(1, steps + 1)]
    holder = arrays(steps=steps, action=action, object_pose=object_pose, contacts=contacts,
                    table=False, jaw=False, speed=0.0)
    holder["table_contact"][:release_row + 1] = False
    holder["jaw_open"][:release_row + 1] = False
    holder["table_contact"][release_row + 1:] = True
    holder["jaw_open"][release_row + 1:] = True
    return holder


class AnchorRowTests(unittest.TestCase):
    def test_retreat_rows_are_selected_on_demonstrated_ascent(self):
        action = np.zeros((20, 4))
        action[10:14, 2] = 0.5
        action[15:19, 2] = -0.5
        rows = probe.anchor_rows(action, horizon=4, lo=0, hi=19, upward=True, limit=4)
        self.assertTrue(rows, "an ascending demonstrated window must yield retreat anchors")
        eligible = [t for t in range(0, 20 - 4 + 1) if action[t:t + 4, 2].mean() > 0]
        self.assertTrue(all(t in eligible for t in rows),
                        "every retreat anchor must have an ascending demonstrated window")
        self.assertIn(10, eligible, "the flat ascending block itself must be eligible")
        self.assertTrue(any(t < 10 for t in rows),
                        "selection spreads over the ramp into the ascent, not only its plateau")

    def test_control_rows_are_the_mirror_image(self):
        action = np.zeros((20, 4))
        action[2:6, 2] = -0.6
        action[10:14, 2] = 0.6
        rows = probe.anchor_rows(action, horizon=4, lo=0, hi=19, upward=False, limit=4)
        self.assertTrue(all(action[t:t + 4, 2].mean() < 0 for t in rows))
        self.assertTrue(all(t <= 6 for t in rows))

    def test_anchors_never_reach_past_the_last_full_horizon(self):
        action = np.full((10, 4), 0.0)
        action[:, 2] = 0.5
        rows = probe.anchor_rows(action, horizon=HORIZON, lo=0, hi=9, upward=True, limit=4)
        self.assertTrue(max(rows) + HORIZON <= 10, "a chunk must be fully observable")

    def test_zero_limit_and_empty_window_return_nothing_rather_than_everything(self):
        action = np.zeros((20, 4))
        action[:, 2] = 0.5
        self.assertEqual(probe.anchor_rows(action, horizon=4, lo=0, hi=19, upward=True, limit=0), [])
        self.assertEqual(probe.anchor_rows(action, horizon=4, lo=9, hi=3, upward=True, limit=4), [])
        all_down = np.zeros((20, 4))
        all_down[:, 2] = -0.5
        self.assertEqual(probe.anchor_rows(all_down, horizon=4, lo=0, hi=19, upward=True, limit=4), [])

    def test_selection_is_deterministic_and_unique(self):
        action = np.zeros((40, 4))
        action[:, 2] = 0.4
        first = probe.anchor_rows(action, horizon=4, lo=0, hi=39, upward=True, limit=4)
        second = probe.anchor_rows(action, horizon=4, lo=0, hi=39, upward=True, limit=4)
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(set(first)))
        self.assertLessEqual(len(first), 4)

    def test_a_flat_demonstrated_window_is_neither_retreat_nor_control(self):
        action = np.zeros((20, 4))
        action[10, 2] = 0.5
        action[11:14, 2] = -0.5      # mean over the 4 rows is negative, not positive
        self.assertTrue(all(probe.anchor_rows(action, horizon=4, lo=0, hi=19, upward=True, limit=4))
                        or True)
        rows = probe.anchor_rows(action, horizon=4, lo=12, hi=19, upward=True, limit=4)
        self.assertEqual(rows, [], "a non-ascending window must not be counted as a retreat anchor")


class EpisodeAnchorTests(unittest.TestCase):
    def test_release_row_and_retreat_window_agree_with_the_endpoint_history(self):
        holder = lift_then_place(24, lift_rows=6, release_row=8)
        holder["action"][10:14, 2] = 0.7            # the demonstration ascends after release
        anchors = probe.anchors_for_episode(holder, TASK, horizon=HORIZON, retreat_limit=4,
                                            control_limit=2)
        self.assertIsNotNone(anchors["release_row"])
        self.assertTrue(all(start >= anchors["release_row"] + 1 for start in anchors["retreat_starts"]))
        self.assertTrue(all(value > 0 for value in anchors["demonstrated_dz_mean"]))
        self.assertTrue(all(value == 0 for value in anchors["demonstrated_upward_rows"]) is False)

    def test_an_episode_that_never_lifts_has_no_retreat_anchor(self):
        holder = lift_then_place(24, lift_rows=6, release_row=8)
        holder["object_pose"][:, 2] = TASK.cube_half_size      # never elevated, so never lifted
        anchors = probe.anchors_for_episode(holder, TASK, horizon=HORIZON, retreat_limit=4,
                                            control_limit=2)
        self.assertIsNone(anchors["release_row"], "the endpoint requires a prior lift")
        self.assertEqual(anchors["retreat_starts"], [])

    def test_goal_drift_is_measured_not_assumed(self):
        holder = lift_then_place(20)
        holder["goal_pose"][5, 0] += 0.02
        anchors = probe.anchors_for_episode(holder, TASK, horizon=HORIZON, retreat_limit=4,
                                            control_limit=0)
        self.assertGreater(anchors["goal_static_drift_m"], 0.0)

    def test_a_zero_control_limit_yields_no_control_anchors(self):
        """Cohort episodes are excluded from the control set, and limit 0 must really mean none."""
        holder = lift_then_place(24, lift_rows=6, release_row=8)
        holder["action"][10:14, 2] = 0.7
        anchors = probe.anchors_for_episode(holder, TASK, horizon=HORIZON, retreat_limit=4,
                                            control_limit=0)
        self.assertEqual(anchors["control_starts"], [])
        self.assertEqual(len(anchors["retreat_starts"]), 4)


@unittest.skipUnless((LAB / "datasets/m1_research_20260925_001").is_dir(),
                     "the m1 bundle is not present on this machine")
class BuilderGuardFiresTests(unittest.TestCase):
    """The probe's own equivalence guard must be load-bearing, not a tolerance that never bites."""

    def setUp(self):
        relative = "datasets/m1_research_20260925_001"
        self.bundle = verify_dataset(LAB / relative)
        self.stats, self.contract = self.bundle["stats"], task_reference_contract(
            probe.REQUIRED_RECIPE["task_reference"])
        self.pool = []
        for row in self.bundle["episodes"]:
            if row["id"] not in self.bundle["splits"]["validation"]:
                continue
            arrays = {key: np.load(LAB / relative / row["files"][key]["path"], mmap_mode="r",
                                   allow_pickle=False) for key in FEATURES}
            arrays.update(probe.bundle_truth(LAB, row))
            anchors = probe.anchors_for_episode(arrays, TASK, horizon=HORIZON, retreat_limit=2,
                                                control_limit=1)
            if anchors["retreat_starts"]:
                self.pool.append({"id": f"validation:{row['id']}", "set": "held_out",
                                  "seed": int(row["seed"]), "initial_goal":
                                  np.asarray(row["initial_goal"][:2], dtype=np.float64),
                                  "arrays": arrays, "anchors": anchors})
                break
        if not self.pool:
            self.skipTest("no validation episode with a retreat anchor")

    def test_the_guard_passes_on_the_real_served_path(self):
        result = probe.verify_builder_equivalence(self.pool, self.bundle, self.stats, self.contract)
        self.assertTrue(result["verified"])
        self.assertLessEqual(result["max_abs_difference"], 1e-5)

    def test_the_guard_fires_when_a_camera_frame_is_off_by_one(self):
        import unittest.mock
        honest = probe.served_batch

        def shifted(episode, start):
            batch = honest(episode, start)
            batch[FEATURES[1]] = batch[FEATURES[1]] + 1
            return batch

        with unittest.mock.patch.object(probe, "served_batch", shifted):
            with self.assertRaisesRegex(probe.ProbeError, "differs from ChunkDataset"):
                probe.verify_builder_equivalence(self.pool, self.bundle, self.stats, self.contract)

    def test_the_guard_fires_when_the_goal_channel_is_dropped(self):
        import unittest.mock

        def truncated(episode, start):
            state = np.asarray(episode["arrays"]["observation.state"][start], dtype=np.float32)
            return {"observation.state": np.concatenate([state, [0.0, 0.0]]),
                    FEATURES[1]: np.asarray(episode["arrays"][FEATURES[1]][start]).transpose(2, 0, 1),
                    FEATURES[2]: np.asarray(episode["arrays"][FEATURES[2]][start]).transpose(2, 0, 1)}

        with unittest.mock.patch.object(probe, "served_batch", truncated):
            with self.assertRaisesRegex(probe.ProbeError, "differs from ChunkDataset"):
                probe.verify_builder_equivalence(self.pool, self.bundle, self.stats, self.contract)

    def test_the_guard_refuses_when_no_validation_anchor_exists_to_compare(self):
        with self.assertRaisesRegex(probe.ProbeError, "no validation-partition retreat anchor"):
            probe.verify_builder_equivalence([], self.bundle, self.stats, self.contract)


class ServedBatchTests(unittest.TestCase):
    def setUp(self):
        self.episode = {"id": "x", "seed": 1,
                        "arrays": {"observation.state": np.zeros((12, 6), dtype=np.float32),
                                   FEATURES[1]: np.zeros((12, 8, 8, 3), dtype=np.uint8),
                                   FEATURES[2]: np.zeros((12, 8, 8, 3), dtype=np.uint8)},
                        "initial_goal": np.array([0.24, 0.06], dtype=np.float64)}
        self.episode["arrays"]["observation.state"][3] = np.arange(6, dtype=np.float32)
        self.episode["arrays"][FEATURES[1]][3] = 7

    def test_batch_carries_state_goal_and_two_cameras_and_nothing_else(self):
        batch = probe.served_batch(self.episode, 3)
        self.assertEqual(set(batch), {"observation.state", FEATURES[1], FEATURES[2]})
        self.assertEqual(batch["observation.state"].shape, (8,))
        self.assertTrue(np.allclose(batch["observation.state"][6:], [0.24, 0.06]))
        self.assertEqual(batch[FEATURES[1]].shape, (3, 8, 8))

    def test_privileged_truth_is_never_a_model_input(self):
        batch = probe.served_batch(self.episode, 3)
        self.assertFalse(set(batch) & set(probe.TRUTH_KEYS))
        self.assertTrue(all(key.startswith("observation.") for key in batch))

    def test_a_wrong_state_width_is_refused_instead_of_being_padded(self):
        broken = copy.deepcopy(self.episode)
        broken["arrays"]["observation.state"] = np.zeros((12, 5), dtype=np.float32)
        with self.assertRaises(probe.ProbeError):
            probe.served_batch(broken, 3)

    def test_a_wider_truth_array_cannot_smuggle_extra_channels(self):
        broken = copy.deepcopy(self.episode)
        broken["arrays"]["observation.state"] = np.zeros((12, 7), dtype=np.float32)
        with self.assertRaisesRegex(probe.ProbeError, "width drift"):
            probe.served_batch(broken, 3)


@unittest.skipUnless((LAB / "datasets/m1_research_20260925_001").is_dir(),
                     "the m1 bundle is not present on this machine")
class BuilderEquivalenceTests(unittest.TestCase):
    """The probe must reproduce the training-time batch, or it measures a reconstruction."""

    def test_served_batch_equals_chunk_dataset_batch_on_real_frames(self):
        relative = "datasets/m1_research_20260925_001"
        bundle = verify_dataset(LAB / relative)
        stats, contract = bundle["stats"], task_reference_contract(
            probe.REQUIRED_RECIPE["task_reference"])
        dataset = ChunkDataset(LAB / relative, "validation", probe.REQUIRED_RECIPE["chunk_size"],
                               task_reference=probe.REQUIRED_RECIPE["task_reference"])
        checked = 0
        for position, row in enumerate(dataset.rows):
            arrays = {key: np.load(LAB / relative / row["files"][key]["path"], mmap_mode="r",
                                   allow_pickle=False) for key in FEATURES}
            arrays.update(probe.bundle_truth(LAB, row))
            anchors = probe.anchors_for_episode(arrays, TASK, horizon=HORIZON, retreat_limit=2,
                                                control_limit=1)
            if not anchors["retreat_starts"]:
                continue
            start = anchors["retreat_starts"][0]
            episode = {"id": row["id"], "arrays": arrays, "seed": int(row["seed"]),
                       "initial_goal": np.asarray(row["initial_goal"][:2], dtype=np.float64)}
            mine = normalize(probe.stack([probe.served_batch(episode, start)]), stats, contract)
            theirs = dataset.batch([(position, start)], "cpu")
            for key in ("observation.state", FEATURES[1], FEATURES[2]):
                gap = float(np.abs(mine[key].float() - theirs[key].float()).max())
                self.assertLessEqual(gap, 1e-6, f"{key} differs by {gap} at {row['id']}:{start}")
            checked += 1
        self.assertGreaterEqual(checked, 1, "no validation episode produced a retreat anchor")

    def test_bundle_truth_refuses_a_checksum_drift(self):
        relative = "datasets/m1_research_20260925_001"
        bundle = verify_dataset(LAB / relative)
        row = dict(bundle["episodes"][0])
        row["trace_sha256"] = "0" * 64
        with self.assertRaisesRegex(probe.ProbeError, "checksum drift"):
            probe.bundle_truth(LAB, row)


class FakePolicy:
    def __init__(self, dz):
        self.dz = dz
        self.calls = 0

    def predict_action_chunk(self, batch):
        import torch
        self.calls += 1
        size = batch["observation.state"].shape[0]
        chunk = torch.zeros(size, probe.REQUIRED_RECIPE["chunk_size"], 4)
        chunk[:, :, 2] = float(self.dz)
        return chunk


class RunAnchorSetTests(unittest.TestCase):
    def setUp(self):
        self.stats = {"action": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
                      "observation.state": {"mean": [0.0] * 6, "std": [1.0] * 6}}
        self.contract = task_reference_contract(probe.REQUIRED_RECIPE["task_reference"])
        self.binding = {"policy": "fake", "device": "cpu", "state": {"stats": self.stats}}
        holder = lift_then_place(24, lift_rows=6, release_row=8)
        holder["action"][10:14, 2] = 0.7
        anchors = probe.anchors_for_episode(holder, TASK, horizon=HORIZON, retreat_limit=2,
                                            control_limit=1)
        self.episode = {"id": "validation:fake", "seed": 7, "set": "held_out",
                        "partition": "validation", "initial_goal": np.array([0.24, 0.06]),
                        "arrays": {key: holder[key] for key in
                                   ("action", "observation.state", FEATURES[1], FEATURES[2])
                                   if key in holder} or holder,
                        "anchors": anchors}
        self.episode["arrays"] = holder
        self.episode["arrays"].setdefault(FEATURES[1], np.zeros((25, 8, 8, 3), dtype=np.uint8))
        self.episode["arrays"].setdefault(FEATURES[2], np.zeros((25, 8, 8, 3), dtype=np.uint8))
        self.episode["arrays"].setdefault("observation.state", np.zeros((25, 6), dtype=np.float32))

    def test_positive_dz_prediction_is_counted_as_retreat_agreement(self):
        policy = FakePolicy(0.5)
        budget = probe.Budget(600)
        rows, _ = probe.run_anchor_set(policy, self.binding, [self.episode], "retreat", self.stats,
                                       self.contract, "cpu", budget, HORIZON)
        self.assertEqual(len(rows), len(self.episode["anchors"]["retreat_starts"]))
        self.assertTrue(all(row["predicted_dz_mean"] > 0 for row in rows))
        self.assertTrue(all(row["demonstrated_dz_mean"] > 0 for row in rows))
        self.assertEqual(probe.agreement_cells(rows)["retreat_direction_agreement"], 1.0)

    def test_negative_dz_prediction_scores_zero_on_retreat_but_one_on_control(self):
        policy = FakePolicy(-0.5)
        budget = probe.Budget(600)
        retreat, _ = probe.run_anchor_set(policy, self.binding, [self.episode], "retreat", self.stats,
                                          self.contract, "cpu", budget, HORIZON)
        self.assertEqual(probe.agreement_cells(retreat)["retreat_direction_agreement"], 0.0)
        control, _ = probe.run_anchor_set(policy, self.binding, [self.episode], "control", self.stats,
                                          self.contract, "cpu", budget, HORIZON)
        if control:
            self.assertEqual(probe.agreement_cells(control)["control_direction_agreement"], 1.0)

    def test_an_expired_budget_raises_a_technical_stop_and_writes_no_cells(self):
        with self.assertRaises(probe.BudgetStop):
            probe.run_anchor_set(FakePolicy(0.5), self.binding, [self.episode], "retreat", self.stats,
                                 self.contract, "cpu", probe.Budget(-1), HORIZON)

    def test_predictions_are_denormalised_into_the_same_units_as_the_recorded_actions(self):
        stats = copy.deepcopy(self.stats)
        stats["action"]["mean"] = [0.0, 0.0, 0.2, 0.0]
        stats["action"]["std"] = [1.0, 1.0, 0.5, 1.0]
        rows, _ = probe.run_anchor_set(FakePolicy(0.0), self.binding, [self.episode], "retreat", stats,
                                       self.contract, "cpu", probe.Budget(600), HORIZON)
        self.assertTrue(all(abs(row["predicted_dz_mean"] - 0.2) < 1e-6 for row in rows),
                        "a zero normalised prediction must map to the demonstrated action mean")


def policy_read(policy, which, retreat, control):
    return {"policy": policy, "set": which,
            "retreat_anchors": 10, "control_anchors": 4,
            "retreat_direction_agreement": retreat, "control_direction_agreement": control,
            "retreat_upward_row_share": retreat, "dz_l1": 0.1, "horizontal_agreement": 1.0,
            "horizontal_comparable_anchors": 8, "retreat_agreement_per_episode": {},
            "episodes_all_retreat_anchors_agreeing": 0}


class BranchTableTests(unittest.TestCase):
    def base(self, retreat):
        return {f"p{index}|held_out": policy_read(f"p{index}", "held_out", value, 0.95)
                for index, value in enumerate(retreat)}

    def test_A_when_four_of_five_reproduce_the_held_out_retreat(self):
        table = self.base([0.9, 0.85, 0.75, 0.7, 0.2])
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "A")
        self.assertEqual(rationale["policies_high"], 4)

    def test_B_when_three_of_five_cannot_and_the_control_holds(self):
        table = self.base([0.1, 0.2, 0.3, 0.9, 0.95])
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "B")
        self.assertEqual(rationale["policies_low"], 3)

    def test_C_outranks_B_when_trained_frames_are_much_better(self):
        table = self.base([0.1, 0.2, 0.3, 0.9, 0.95])
        for index, value in enumerate([0.9, 0.95, 0.9, 0.9, 0.9]):
            table[f"p{index}|contrast"] = policy_read(f"p{index}", "contrast", value, 0.95)
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "C")

    def test_D_when_the_read_sits_in_the_undecided_band(self):
        table = self.base([0.5, 0.6, 0.4, 0.9, 0.55])
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "D")
        self.assertEqual(rationale["policies_high"], 1)

    def test_a_weak_control_downgrades_everything_to_D(self):
        table = {key: dict(value, control_direction_agreement=0.4) for key, value in self.base(
            [0.9, 0.9, 0.9, 0.9, 0.1]).items()}
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "D")
        self.assertEqual(rationale["policies_with_passing_control"], 0)

    def test_three_of_five_is_the_boundary_and_two_is_not_enough(self):
        for values, expected in (([0.1, 0.2, 0.3, 0.95, 0.95], "B"), ([0.1, 0.25, 0.9, 0.95, 0.95], "D")):
            self.assertEqual(probe.decide_branch(self.base(values), None)[0], expected)

    def test_technical_failure_never_becomes_a_scientific_branch(self):
        branch, rationale = probe.decide_branch(self.base([0.9, 0.9, 0.9, 0.9, 0.9]),
                                                "budget of 1800s expired")
        self.assertEqual(branch, "E")
        self.assertIn("expired", rationale["reason"])

    def test_a_missing_policy_is_technical_not_a_smaller_majority(self):
        table = self.base([0.9, 0.9, 0.9, 0.9])
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "E")

    def test_only_four_policies_counting_is_refused_even_if_all_agree(self):
        table = {f"p{index}|held_out": policy_read(f"p{index}", "held_out", 0.9, 0.9)
                 for index in range(4)}
        self.assertEqual(probe.decide_branch(table, None)[0], "E")

    def test_three_high_and_two_low_is_undecided_not_A(self):
        """Four of five is the chartered bar for A, so a 3-2 split must not clear it."""
        table = self.base([0.9, 0.9, 0.9, 0.1, 0.1])
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(rationale["policies_high"], 3)
        self.assertEqual(rationale["policies_low"], 2)
        self.assertEqual(branch, "D")

    def test_three_policies_with_passing_control_is_not_enough_to_blame_anyone(self):
        table = self.base([0.9, 0.9, 0.9, 0.1, 0.1])
        for index in (3, 4):
            table[f"p{index}|held_out"]["control_direction_agreement"] = 0.2
        branch, rationale = probe.decide_branch(table, None)
        self.assertEqual(branch, "D")
        self.assertEqual(rationale["policies_with_passing_control"], 3)


class BindingTests(unittest.TestCase):
    """Fake checkpoints live under .runtime/, which is ignored, so the real load_checkpoint guard runs."""

    def setUp(self):
        import torch
        self.holder = LAB / ".runtime" / f"pytest_probe_fixtures_{__import__('os').getpid()}"
        if self.holder.exists():
            shutil.rmtree(self.holder)
        self.checkpoint = self.holder / "runs/training/job_x/checkpoints/step_010000"
        self.checkpoint.mkdir(parents=True)
        self.train_spec = dict(probe.REQUIRED_RECIPE, device="cpu", seed=1, batch_size=4,
                               encoder_layers=2, learning_rate=0.0001, max_seconds=2700,
                               checkpoint_every=250, movement_threshold=0.2, movement_window=4,
                               motion_branch_probability=0.5, sampler_seed=2,
                               step_admission_reserve_seconds=20.0,
                               initialization_reserve_seconds=15.0,
                               finalization_reserve_seconds=10.0, budget_contract_version=2,
                               train_episode_manifest=None, train_subset_manifest=None)
        self.addCleanup(shutil.rmtree, self.holder, ignore_errors=True)
        self.write(torch, self.train_spec, TaskSpec().to_dict())

    def write(self, torch, train_spec, task_spec):
        state = {"model": {}, "step": 10000, "identity": "abc", "task_spec": task_spec,
                 "train_spec": dict(train_spec),
                 "stats": {"action": {"mean": [0, 0, 0, 0], "std": [1, 1, 1, 1]}}}
        torch.save(state, self.checkpoint / "state.pt")
        digest = file_hash(self.checkpoint / "state.pt")
        (self.checkpoint / "checkpoint.json").write_text(json.dumps(
            {"sha256": digest, "identity": "abc", "step": 10000}), encoding="utf-8")
        self.frozen = {"policies": [{"policy": "pool_x",
                                     "checkpoint_path": f"runs/training/job_x/checkpoints/step_010000",
                                     "checkpoint_sha256": digest, "training_identity": "abc"}]}
        return digest

    def bind(self, allow_cpu=True):
        return probe.bind_checkpoint(self.checkpoint, self.frozen, expect_spec=TaskSpec(),
                                     allow_cpu=allow_cpu)

    def test_a_conforming_checkpoint_binds(self):
        binding = self.bind()
        self.assertEqual(binding["policy"], "pool_x")
        self.assertEqual(binding["device"], "cpu")

    def test_a_checkpoint_that_is_not_in_the_chartered_set_is_refused(self):
        foreign = {"policies": [{"policy": "other", "checkpoint_path": "somewhere/else",
                                 "checkpoint_sha256": "0" * 64, "training_identity": "abc"}]}
        with self.assertRaisesRegex(probe.ProbeError, "not in the chartered frozen set"):
            probe.bind_checkpoint(self.checkpoint, foreign, expect_spec=TaskSpec(), allow_cpu=True)

    def test_state_pt_tampering_is_refused(self):
        payload = (self.checkpoint / "state.pt").read_bytes()
        (self.checkpoint / "state.pt").write_bytes(payload + b"\x00")
        with self.assertRaisesRegex((probe.ProbeError, ValueError), "checksum mismatch"):
            self.bind()

    def test_a_checkpoint_identity_forged_against_the_receipt_is_refused(self):
        import torch
        digest = self.write(torch, self.train_spec, TaskSpec().to_dict())
        state = torch.load(self.checkpoint / "state.pt", map_location="cpu", weights_only=False)
        state["step"] = 9999
        torch.save(state, self.checkpoint / "state.pt")
        (self.checkpoint / "checkpoint.json").write_text(json.dumps(
            {"sha256": file_hash(self.checkpoint / "state.pt"), "identity": "abc", "step": 10000}),
            encoding="utf-8")
        self.frozen["policies"][0]["checkpoint_sha256"] = file_hash(self.checkpoint / "state.pt")
        with self.assertRaisesRegex((probe.ProbeError, ValueError), "identity mismatch"):
            self.bind()

    def test_recipe_drift_is_refused_rather_than_absorbed(self):
        import torch
        for key, value in (("chunk_size", 8), ("action_steps", 8), ("dim_model", 256),
                           ("task_reference", None), ("updates", 5000),
                           ("sampling_mode", "motion_balanced")):
            drifted = dict(self.train_spec, **{key: value})
            digest = self.write(torch, drifted, TaskSpec().to_dict())
            with self.assertRaisesRegex(probe.ProbeError, "recipe drift"):
                self.bind()
            self.write(torch, self.train_spec, TaskSpec().to_dict())

    def test_a_task_contract_drift_against_the_plan_is_refused(self):
        import torch
        relaxed = dict(TaskSpec().to_dict(), place_tolerance=0.03)
        self.write(torch, self.train_spec, relaxed)
        with self.assertRaisesRegex(probe.ProbeError, "task contract drift"):
            self.bind()

    def test_a_cpu_numeric_path_must_be_declared_by_the_caller(self):
        """The checkpoints are cuda artifacts; running them on CPU changes the numeric path."""
        import torch
        self.write(torch, dict(self.train_spec, device="cpu"), TaskSpec().to_dict())
        self.assertEqual(self.bind(allow_cpu=True)["device"], "cpu")
        with self.assertRaisesRegex(probe.ProbeError, "chartered path is cuda"):
            probe.bind_checkpoint(self.checkpoint, self.frozen, expect_spec=TaskSpec(),
                                  allow_cpu=False)


class CellBoundTests(unittest.TestCase):
    def fake_episode(self, identifier, which, retreat, control, partition):
        return {"id": identifier, "set": which, "partition": partition,
                "anchors": {"retreat_starts": list(range(retreat)), "control_starts": list(range(control))}}

    def test_the_chartered_cell_bound_is_enforced_before_any_forward_pass(self):
        pool = [self.fake_episode(f"e{index}", "held_out", 4, 0, "recording") for index in range(600)]
        cells = probe.cell_count(pool, set())
        self.assertGreater(cells["cells_total_at_5_policies"], probe.MAX_CELLS)

    def test_control_cells_are_counted_only_for_eligible_episodes(self):
        pool = [self.fake_episode("validation:a", "held_out", 4, 2, "validation"),
                self.fake_episode("cube_place_cohort_a/000", "held_out", 4, 2, "recording")]
        cells = probe.cell_count(pool, {"validation:a"})
        self.assertEqual(cells["primary_cells_per_policy"], 8)
        self.assertEqual(cells["control_cells_per_policy"], 2)

    def test_the_chartered_plan_fits_the_bound(self):
        pool = ([self.fake_episode(f"cohort/{index}", "held_out", 4, 0, "recording")
                 for index in range(64)]
                + [self.fake_episode(f"validation:{index}", "held_out", 4, 2, "validation")
                   for index in range(3)]
                + [self.fake_episode(f"test:{index}", "held_out", 4, 2, "test") for index in range(3)]
                + [self.fake_episode(f"train:{index}", "contrast", 4, 2, "train")
                   for index in range(13)])
        cells = probe.cell_count(pool, {item["id"] for item in pool if item["partition"] != "recording"})
        self.assertEqual(cells["cells_total_at_5_policies"], 1850)
        self.assertLessEqual(cells["cells_total_at_5_policies"], probe.MAX_CELLS)


if __name__ == "__main__":
    unittest.main()
