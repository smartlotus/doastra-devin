"""Phase-frame subset manifest and phase_balanced sampling contract tests.

A1 placement-phase arm (plans/20260927_a1_placement/A1_SPEC_FROZEN.md): the
single intervention is a frozen sampling manifest whose candidate starts cover
lower/release phase frames derived from the action stream (closed grip +
descending, and closed->open transitions). Tests use the real development
dataset's train episodes plus synthetic actions; nothing trains or renders.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from manipulation_lab.dataset import (
    PHASE_FRAME_SUBSET_SCHEMA,
    ChunkDataset,
    create_phase_frame_subset_manifest,
    phase_candidate_starts,
    phase_frame_mask,
    verify_phase_frame_subset_manifest,
    write_phase_frame_subset_manifest,
)
from manipulation_lab.learning import TrainSpec
from manipulation_lab.storage import ROOT, file_hash, inside, read_json

DATASET = ROOT / "datasets/cube_place_cohort_a"


def synthetic_actions(closed_descending=(2, 3, 4), release_at=7, frames=12):
    actions = np.zeros((frames, 4), dtype=np.float64)
    actions[:, 3] = -1.0                      # open by default
    actions[1:6, 3] = 1.0                     # closed window
    actions[5:8, 2] = -0.02                   # descending while closed (2..4 in window)
    actions[8:, 3] = -1.0                     # release transition at 7->8 covered by 7
    for frame in closed_descending:
        actions[frame, 2] = -0.02
    actions[release_at, 3] = 1.0 if release_at < 5 else actions[release_at, 3]
    # force a closed->open transition exactly at release_at
    actions[:release_at, 3] = np.where(actions[:release_at, 3] > 0, actions[:release_at, 3], 1.0)
    actions[release_at:, 3] = -1.0
    actions[1:5, 2] = -0.02
    return actions


class PhaseFrameMaskTests(unittest.TestCase):
    def test_lower_requires_closed_grip_and_descent(self):
        actions = np.zeros((6, 4))
        actions[:, 3] = 1.0                       # closed
        actions[2, 2] = -0.02                     # descending at frame 2 only
        mask = phase_frame_mask(actions)
        self.assertEqual(mask.tolist(), [False, False, True, False, False, False])

    def test_open_descent_is_not_lower(self):
        actions = np.zeros((6, 4))
        actions[:, 3] = -1.0                      # open
        actions[2, 2] = -0.02
        self.assertFalse(phase_frame_mask(actions).any())

    def test_release_transition_is_marked_on_the_closed_side(self):
        actions = np.zeros((6, 4))
        actions[:4, 3] = 1.0                      # closed 0..3
        actions[4:, 3] = -1.0                     # open from 4
        mask = phase_frame_mask(actions)
        self.assertTrue(mask[3])
        self.assertFalse(mask[4])

    def test_malformed_actions_are_rejected(self):
        with self.assertRaises(ValueError):
            phase_frame_mask(np.zeros((3, 5)))
        with self.assertRaises(ValueError):
            phase_frame_mask(np.zeros((0, 4)))


class PhaseCandidateStartsTests(unittest.TestCase):
    def test_window_containing_a_phase_frame_is_a_candidate(self):
        actions = np.zeros((8, 4))
        actions[:, 3] = 1.0
        actions[5, 2] = -0.02                     # lower frame at 5
        starts = phase_candidate_starts(actions, window=4)
        self.assertEqual(starts, [2, 3, 4, 5])    # windows [2..5],[3..6],[4..7],[5..8]

    def test_release_transition_yields_candidates(self):
        actions = np.zeros((8, 4))
        actions[:4, 3] = 1.0
        actions[4:, 3] = -1.0
        starts = phase_candidate_starts(actions, window=2)
        self.assertEqual(starts, [2, 3])          # windows [2,3] and [3,4] contain the transition

    def test_no_phase_frames_yields_no_candidates(self):
        actions = np.zeros((8, 4))
        actions[:, 3] = -1.0
        self.assertEqual(phase_candidate_starts(actions, window=4), [])


class PhaseManifestTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / ".runtime/tmp"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(self.temporary.cleanup)

    def _train_episode_with_lower_frames(self):
        bundle = read_json(DATASET / "bundle.json")["payload"]
        for episode_id in sorted(bundle["splits"]["train"]):
            row = next(r for r in bundle["episodes"] if r["id"] == episode_id)
            actions = np.load(DATASET / row["files"]["action"]["path"], mmap_mode="r", allow_pickle=False)
            if len(phase_candidate_starts(np.asarray(actions), window=4)) >= 5:
                return episode_id
        self.fail("fixture train partition must contain lower/release frames")

    def test_create_and_verify_roundtrip(self):
        episode_id = self._train_episode_with_lower_frames()
        payload = create_phase_frame_subset_manifest(DATASET, [episode_id], window=4)
        self.assertEqual(payload["schema_version"], PHASE_FRAME_SUBSET_SCHEMA)
        self.assertEqual(payload["purpose"], "development_only")
        self.assertEqual(payload["partition"], "train")
        self.assertIn("candidate_starts_sha256", payload)
        self.assertGreater(payload["episodes"][episode_id]["candidate_start_count"], 0)
        path = inside(Path(self.temporary.name) / "phase_subset.json")
        write_phase_frame_subset_manifest(path, payload)
        bundle = read_json(DATASET / "bundle.json")["payload"]
        verified, manifest_hash = verify_phase_frame_subset_manifest(path, DATASET, bundle, window=4)
        self.assertEqual(verified["episode_ids"], [episode_id])
        self.assertEqual(manifest_hash, file_hash(path))

    def test_verification_rejects_candidate_drift(self):
        from manipulation_lab.storage import digest
        episode_id = self._train_episode_with_lower_frames()
        payload = create_phase_frame_subset_manifest(DATASET, [episode_id], window=4)
        payload["candidate_starts"][episode_id] = [0, 1, 2]
        payload["candidate_starts_sha256"] = digest(payload["candidate_starts"])
        path = inside(Path(self.temporary.name) / "drifted.json")
        write_phase_frame_subset_manifest(path, payload)
        bundle = read_json(DATASET / "bundle.json")["payload"]
        with self.assertRaisesRegex(ValueError, "Phase candidate drift"):
            verify_phase_frame_subset_manifest(path, DATASET, bundle, window=4)
    def test_rejects_non_train_members(self):
        bundle = read_json(DATASET / "bundle.json")["payload"]
        outside = sorted(set(bundle["splits"]["validation"]) | set(bundle["splits"]["test"]))
        with self.assertRaisesRegex(ValueError, "train members"):
            create_phase_frame_subset_manifest(DATASET, outside[:1], window=4)


class PhaseBalancedContractTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / ".runtime/tmp"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(self.temporary.cleanup)
        self.spec = TrainSpec(
            updates=1, batch_size=1, chunk_size=4, action_steps=1, dim_model=64,
            encoder_layers=1, max_seconds=60, checkpoint_every=1, device="cpu",
            purpose="development_only", resource_scope="manipulation_lab",
            sampling_mode="phase_balanced", movement_window=4, seed=85301,
            sampler_seed=85302, train_subset_manifest="configs/phase_subset_fixture.json")

    def test_trainspec_accepts_phase_balanced_with_manifest(self):
        self.assertEqual(self.spec.sampling_mode, "phase_balanced")

    def test_research_purpose_accepts_frozen_phase_manifest(self):
        # A1 runs the placement arm at 10000 updates under research purpose;
        # the schema-verified manifest (not the purpose label) carries the
        # sampling contract. Dose manifests remain development_only.
        spec = TrainSpec(
            updates=10000, batch_size=4, chunk_size=16, action_steps=4, dim_model=128,
            encoder_layers=2, max_seconds=2700, checkpoint_every=250, device="cuda",
            purpose="research", resource_scope="shared_project",
            sampling_mode="phase_balanced", movement_window=4, seed=879401,
            sampler_seed=879402, train_subset_manifest="configs/a1_phase_subset_20260927_001.json")
        self.assertEqual(spec.updates, 10000)
        self.assertEqual(spec.sampling_mode, "phase_balanced")

    def test_phase_balanced_requires_manifest(self):
        with self.assertRaisesRegex(ValueError, "phase_balanced requires"):
            TrainSpec(**{**self.spec.__dict__, "sampling_mode": "phase_balanced",
                         "train_subset_manifest": None})

    def test_sampling_contract_validates_phase_candidates(self):
        episode_id = self._train_episode_with_lower_frames()
        payload = create_phase_frame_subset_manifest(DATASET, [episode_id], window=4)
        data = ChunkDataset(DATASET, "train", self.spec.chunk_size, bundle=read_json(DATASET / "bundle.json")["payload"],
                            episode_ids=[episode_id], task_reference=None)
        contract = data.sampling_contract(
            mode="phase_balanced", movement_window=4,
            candidate_starts={episode_id: payload["candidate_starts"][episode_id]})
        self.assertEqual(contract["algorithm"], "episode_then_bernoulli_uniform_or_phase_start_v1")
        with self.assertRaisesRegex(ValueError, "[Pp]hase candidate drift"):
            data.sampling_contract(mode="phase_balanced", movement_window=4,
                                   candidate_starts={episode_id: [0, 1]})

    def test_unknown_mode_still_rejected(self):
        data = ChunkDataset(DATASET, "train", 4, bundle=read_json(DATASET / "bundle.json")["payload"])
        with self.assertRaisesRegex(ValueError, "Unknown sampling mode"):
            data.sampling_contract(mode="phase_magic", movement_window=4)

    def _train_episode_with_lower_frames(self):
        bundle = read_json(DATASET / "bundle.json")["payload"]
        for episode_id in sorted(bundle["splits"]["train"]):
            row = next(r for r in bundle["episodes"] if r["id"] == episode_id)
            actions = np.load(DATASET / row["files"]["action"]["path"], mmap_mode="r", allow_pickle=False)
            if len(phase_candidate_starts(np.asarray(actions), window=4)) >= 5:
                return episode_id
        self.fail("fixture train partition must contain lower/release frames")


if __name__ == "__main__":
    unittest.main()
