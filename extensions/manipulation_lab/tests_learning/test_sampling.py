import tempfile
import unittest
from pathlib import Path

import numpy as np

from manipulation_lab.dataset import (
    ChunkDataset,
    FEATURES,
    create_sampling_subset_manifest,
    motion_candidate_starts,
    verify_dataset,
    verify_sampling_subset_manifest,
    write_sampling_subset_manifest,
)
from manipulation_lab.learning import TrainSpec
from manipulation_lab.storage import ROOT, digest, file_hash, inside, write_json


def action_array(frames=10, active=(3, 8)):
    actions = np.zeros((frames, 4), dtype=np.float32)
    for index in active:
        actions[index, 0] = 1.0
    return actions


def fake_chunk_dataset(arrays):
    dataset = object.__new__(ChunkDataset)
    dataset.partition = "train"
    dataset.rows = [{"id": f"episode_{i}", "frames": len(row["action"])} for i, row in enumerate(arrays)]
    dataset.arrays = arrays
    dataset.chunk_size = 16
    dataset._sampling_contract_cache = {}
    return dataset


class ScriptedRng:
    def __init__(self, integers, randoms):
        self._integers = iter(integers)
        self._randoms = iter(randoms)

    def integers(self, high, size=None):
        if size is not None:
            raise AssertionError("motion sampler must draw each item independently")
        value = next(self._integers)
        if not 0 <= value < high:
            raise AssertionError(f"scripted integer {value} outside [0,{high})")
        return value

    def random(self):
        return next(self._randoms)


class SamplingContractTests(unittest.TestCase):
    def test_motion_candidates_include_only_valid_window_starts(self):
        actions = action_array(frames=10, active=(3, 8))
        self.assertEqual(motion_candidate_starts(actions, threshold=.2, window=4), [0, 1, 2, 3, 5, 6, 7, 8])

    def test_uniform_sampler_preserves_legacy_rng_sequence(self):
        arrays = [{"action": action_array(frames=5, active=(2,))},
                  {"action": action_array(frames=9, active=(1, 6))}]
        dataset = fake_chunk_dataset(arrays)
        expected_rng = np.random.default_rng(85102)
        episode_indices = expected_rng.integers(len(dataset.rows), size=16)
        expected = [(int(e), int(expected_rng.integers(dataset.rows[int(e)]["frames"]))) for e in episode_indices]
        expected_state = expected_rng.bit_generator.state
        actual_rng = np.random.default_rng(85102)
        actual = dataset.sample(actual_rng, 16)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_rng.bit_generator.state, expected_state)

    def test_motion_balanced_sampler_routes_each_branch_and_logs_ids(self):
        dataset = fake_chunk_dataset([{"action": action_array()}])
        contract = dataset.sampling_contract(mode="motion_balanced", movement_threshold=.2,
            movement_window=4, motion_branch_probability=.5)
        rng = ScriptedRng(integers=[0, 2, 0, 5], randoms=[.1, .9])
        indices, trace = dataset.sample(rng, 2, sampling_contract=contract, return_trace=True)
        self.assertEqual(indices, [(0, 2), (0, 5)])
        self.assertEqual([row["branch"] for row in trace], ["motion", "uniform"])
        self.assertTrue(all(row["episode_id"] == "episode_0" for row in trace))
        self.assertEqual([row["start_frame"] for row in trace], [2, 5])

    def test_motion_sampler_rng_state_replays_identical_episode_starts(self):
        dataset = fake_chunk_dataset([{"action": action_array()}, {"action": action_array(active=(1, 6))}])
        contract = dataset.sampling_contract(mode="motion_balanced", movement_threshold=.2,
            movement_window=4, motion_branch_probability=.5)
        rng = np.random.default_rng(85102)
        dataset.sample(rng, 5, sampling_contract=contract)
        state = rng.bit_generator.state
        expected = dataset.sample(rng, 8, sampling_contract=contract, return_trace=True)
        resumed_rng = np.random.default_rng()
        resumed_rng.bit_generator.state = state
        actual = dataset.sample(resumed_rng, 8, sampling_contract=contract, return_trace=True)
        self.assertEqual(actual, expected)

    def test_motion_balanced_sampler_refuses_empty_candidate_set(self):
        dataset = fake_chunk_dataset([{"action": np.zeros((10, 4), dtype=np.float32)}])
        with self.assertRaisesRegex(ValueError, "No horizontal-motion starts"):
            dataset.sampling_contract(mode="motion_balanced")

    def test_motion_balanced_requires_known_mode_and_subset_contract(self):
        dataset = fake_chunk_dataset([{"action": action_array()}])
        with self.assertRaisesRegex(ValueError, "Unknown sampling mode"):
            dataset.sampling_contract(mode="loss_weighted")
        with self.assertRaisesRegex(ValueError, "Sampler contract"):
            dataset.sample(np.random.default_rng(1), 1, sampling_contract={"mode": "motion_balanced"})
        with self.assertRaisesRegex(ValueError, "train_subset_manifest"):
            TrainSpec(sampling_mode="motion_balanced")
        with self.assertRaisesRegex(ValueError, "sampling_mode"):
            TrainSpec(sampling_mode="loss_weighted")

    def test_subset_manifest_uses_train_member_and_rechecks_candidate_hash(self):
        runtime_tmp = ROOT / ".runtime/tmp"
        runtime_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runtime_tmp) as temp:
            dataset_path = inside(Path(temp) / "dataset")
            array_path = dataset_path / "episodes/train_0/action.npy"
            array_path.parent.mkdir(parents=True)
            actions = action_array()
            np.save(array_path, actions, allow_pickle=False)
            row = {"id": "train_0", "seed": 83, "frames": len(actions),
                   "files": {"action": {"path": "episodes/train_0/action.npy", "sha256": file_hash(array_path)}}}
            other = [{"id": "validation_0"}, {"id": "test_0"}]
            bundle = {"schema": 1, "source": "simulation_expert",
                      "splits": {"train": ["train_0"], "validation": ["validation_0"], "test": ["test_0"]},
                      "episodes": [row, *other]}
            write_json(dataset_path / "bundle.json", {"payload": bundle, "sha256": digest(bundle)})
            manifest = create_sampling_subset_manifest(dataset_path, ["train_0"], movement_threshold=.2, movement_window=4)
            self.assertEqual(manifest["candidate_starts"]["train_0"], [0, 1, 2, 3, 5, 6, 7, 8])
            manifest_path = inside(Path(temp) / "SUBSET_AND_CANDIDATES.json")
            write_sampling_subset_manifest(manifest_path, manifest)
            checked, manifest_hash = verify_sampling_subset_manifest(manifest_path, dataset_path, bundle,
                movement_threshold=.2, movement_window=4)
            self.assertEqual(checked["candidate_starts_sha256"], manifest["candidate_starts_sha256"])
            self.assertEqual(manifest_hash, file_hash(manifest_path))
            changed_summary = {**manifest, "episodes": {"train_0": {**manifest["episodes"]["train_0"],
                "moving_frame_count_dx": 999}}}
            write_json(manifest_path, changed_summary, replace=True)
            with self.assertRaisesRegex(ValueError, "summary drift"):
                verify_sampling_subset_manifest(manifest_path, dataset_path, bundle,
                    movement_threshold=.2, movement_window=4)
            with self.assertRaisesRegex(ValueError, "original train members"):
                create_sampling_subset_manifest(dataset_path, ["test_0"])

    def test_partition_scoped_verification_does_not_open_test_arrays(self):
        runtime_tmp = ROOT / ".runtime/tmp"
        runtime_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runtime_tmp) as temp:
            dataset_path = inside(Path(temp) / "dataset")
            spec = {"image_size": 2}
            rows, split_map, train_values = [], {"train": [], "validation": [], "test": []}, None
            for part, episode_id in (("train", "tr"), ("validation", "va"), ("test", "te")):
                actions = np.asarray([[0., 0., 0., -1.], [0., 1., 0., 1.]], dtype=np.float32)
                states = np.arange(18, dtype=np.float32).reshape(3, 6)
                top = np.zeros((3, 2, 2, 3), dtype=np.uint8)
                side = np.full((3, 2, 2, 3), 10, dtype=np.uint8)
                arrays = {"action": actions, "observation.state": states,
                          "observation.images.cam_top": top, "observation.images.cam_side": side}
                files = {}
                for key, array in arrays.items():
                    relative = f"episodes/{episode_id}/{key}.npy"
                    if part != "test":
                        path = dataset_path / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.save(path, array, allow_pickle=False)
                        checksum = file_hash(path)
                    else:
                        checksum = "test-array-must-not-be-opened"
                    files[key] = {"path": relative, "sha256": checksum}
                row = {"id": episode_id, "group": episode_id, "seed": len(rows), "frames": 2, "files": files}
                rows.append(row)
                split_map[part].append(episode_id)
                if part == "train":
                    train_values = arrays
            stats = {}
            for key in ("observation.state", "action"):
                values = train_values[key][:2].astype(np.float64)
                stats[key] = {"mean": values.mean(0).tolist(), "std": np.maximum(values.std(0), 1e-3).tolist()}
            bundle = {"schema": 1, "source": "simulation_expert", "task_contract": {"spec": spec},
                      "episodes": rows, "splits": split_map, "stats_from": ["tr"], "stats": stats}
            write_json(dataset_path / "bundle.json", {"payload": bundle, "sha256": digest(bundle)})
            verified = verify_dataset(dataset_path, verify_sources=False, partitions=("train", "validation"))
            self.assertEqual(verified["splits"], split_map)
            self.assertFalse((dataset_path / "episodes/te/action.npy").exists())


if __name__ == "__main__":
    unittest.main()
