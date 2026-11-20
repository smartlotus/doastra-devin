"""v2 phase-frame manifest tests: approach ∪ lower ∪ release candidates.

A2 placement arm (plans/20260927_a2_placement/A2_SPEC_FROZEN.md): the sampled
manifest adds APPROACH frames (open-grip motion before the first grasp) to the
A1 lower/release set, targeting the never_grasped failure mode. Synthetic
derivation tests plus real-dataset manifest roundtrip; nothing trains.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from manipulation_lab.dataset import (
    PHASE_FRAME_SUBSET_SCHEMA_V2,
    ChunkDataset,
    create_phase_frame_subset_manifest_v2,
    phase_candidate_starts_v2,
    phase_frame_mask_v2,
    verify_phase_frame_subset_manifest_v2,
    write_phase_frame_subset_manifest_v2,
)
from manipulation_lab.learning import TrainSpec
from manipulation_lab.storage import ROOT, file_hash, inside, read_json

DATASET = ROOT / "datasets/cube_place_cohort_a"


def approach_actions(frames=14, first_closed=9, motion_frames=(1, 2, 5, 6)):
    """Open-grip episode that closes at first_closed; motion on chosen frames."""
    actions = np.zeros((frames, 4))
    actions[:, 3] = -1.0
    actions[first_closed:, 3] = 1.0
    for frame in motion_frames:
        actions[frame, 0] = 0.02 if frame < first_closed else 0.0
    return actions


class ApproachDerivationTests(unittest.TestCase):
    def test_open_motion_before_first_closed_is_approach(self):
        actions = approach_actions(motion_frames=(1, 2))
        mask = phase_frame_mask_v2(actions, phases=("approach",))
        self.assertEqual(mask.tolist()[:9], [False, True, True, False, False, False, False, False, False])
        self.assertFalse(mask[9:].any())      # closed frames are never approach

    def test_open_motion_after_release_is_not_approach(self):
        actions = approach_actions()
        actions[12, 0] = 0.02                 # post-close open-frame motion
        mask = phase_frame_mask_v2(actions, phases=("approach",))
        self.assertFalse(mask[12])

    def test_lower_and_release_compose_with_approach(self):
        actions = approach_actions()
        actions[10, 2] = -0.02                # closed + descending -> lower
        actions[:10, 3] = np.where(np.arange(10) == 9, actions[:10, 3], actions[:10, 3])
        actions[9:12, 3] = 1.0
        actions[12:, 3] = -1.0                # release transition at 11
        actions[10, 2] = -0.02
        mask = phase_frame_mask_v2(actions, phases=("approach", "lower", "release"))
        self.assertTrue(mask[1])              # approach
        self.assertTrue(mask[10])             # lower
        self.assertTrue(mask[11])             # release transition

    def test_never_closed_episode_counts_all_open_motion_as_approach(self):
        actions = np.zeros((8, 4))
        actions[:, 3] = -1.0
        actions[2, 1] = 0.02
        mask = phase_frame_mask_v2(actions, phases=("approach",))
        self.assertTrue(mask[2])
        self.assertFalse(mask[0])

    def test_unknown_phase_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown phases"):
            phase_frame_mask_v2(np.zeros((6, 4)), phases=("hover",))

    def test_v2_candidate_starts_window(self):
        actions = approach_actions(motion_frames=(1, 2))
        # approach frames at 1,2 -> windows [0,1),[1,2),[2,3) all contain one
        self.assertEqual(phase_candidate_starts_v2(actions, window=2, phases=("approach",)),
                         [0, 1, 2])


class PhaseManifestV2Tests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / ".runtime/tmp"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(self.temporary.cleanup)
        self.bundle = read_json(DATASET / "bundle.json")["payload"]

    def _train_episode(self, min_starts=5):
        for episode_id in sorted(self.bundle["splits"]["train"]):
            row = next(r for r in self.bundle["episodes"] if r["id"] == episode_id)
            actions = np.load(DATASET / row["files"]["action"]["path"], mmap_mode="r", allow_pickle=False)
            if len(phase_candidate_starts_v2(np.asarray(actions), window=4)) >= min_starts:
                return episode_id
        self.fail("fixture train partition must contain v2 phase frames")

    def test_create_verify_roundtrip_records_phases(self):
        episode_id = self._train_episode()
        payload = create_phase_frame_subset_manifest_v2(DATASET, [episode_id], window=4)
        self.assertEqual(payload["schema_version"], PHASE_FRAME_SUBSET_SCHEMA_V2)
        self.assertEqual(payload["phases"], ["approach", "lower", "release"])
        path = inside(Path(self.temporary.name) / "v2_subset.json")
        write_phase_frame_subset_manifest_v2(path, payload)
        verified, manifest_hash = verify_phase_frame_subset_manifest_v2(path, DATASET, self.bundle, window=4)
        self.assertEqual(verified["episode_ids"], [episode_id])
        self.assertEqual(manifest_hash, file_hash(path))

    def test_verification_rejects_drift_and_bad_phases(self):
        from manipulation_lab.storage import digest
        episode_id = self._train_episode()
        payload = create_phase_frame_subset_manifest_v2(DATASET, [episode_id], window=4)
        payload["candidate_starts"][episode_id] = [0]
        payload["candidate_starts_sha256"] = digest(payload["candidate_starts"])
        path = inside(Path(self.temporary.name) / "drifted.json")
        write_phase_frame_subset_manifest_v2(path, payload)
        with self.assertRaisesRegex(ValueError, "Phase candidate drift"):
            verify_phase_frame_subset_manifest_v2(path, DATASET, self.bundle, window=4)
        payload["candidate_starts"][episode_id] = create_phase_frame_subset_manifest_v2(
            DATASET, [episode_id], window=4)["candidate_starts"][episode_id]
        payload["candidate_starts_sha256"] = digest(payload["candidate_starts"])
        payload["phases"] = ["hover"]
        path2 = inside(Path(self.temporary.name) / "badphases.json")
        write_phase_frame_subset_manifest_v2(path2, payload)
        # rewrite with the tampered phases via plain json (schema field intact)
        import json as _json
        raw = _json.loads(Path(path2).read_text())
        raw["phases"] = ["hover"]
        Path(path2).write_text(_json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "phases invalid"):
            verify_phase_frame_subset_manifest_v2(path2, DATASET, self.bundle, window=4)

    def test_contract_validates_v2_candidates_with_phases(self):
        episode_id = self._train_episode()
        payload = create_phase_frame_subset_manifest_v2(DATASET, [episode_id], window=4)
        data = ChunkDataset(DATASET, "train", 16, bundle=self.bundle, episode_ids=[episode_id])
        contract = data.sampling_contract(
            mode="phase_balanced", movement_window=4, phases=("approach", "lower", "release"),
            candidate_starts=payload["candidate_starts"])
        self.assertEqual(contract["algorithm"], "episode_then_bernoulli_uniform_or_phase_start_v1")
        with self.assertRaisesRegex(ValueError, "Phase candidate drift"):
            data.sampling_contract(mode="phase_balanced", movement_window=4,
                                   phases=("lower", "release"),
                                   candidate_starts=payload["candidate_starts"])


if __name__ == "__main__":
    unittest.main()
