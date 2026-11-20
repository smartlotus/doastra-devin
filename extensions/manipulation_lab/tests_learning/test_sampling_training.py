import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from manipulation_lab.dataset import create_sampling_subset_manifest, motion_candidate_starts, write_sampling_subset_manifest
from manipulation_lab.learning import TrainSpec, load_checkpoint, train
from manipulation_lab.storage import ROOT, file_hash, inside, read_json


DATASET = ROOT / "datasets/cube_place_cohort_a"


class MotionSamplingTrainingTests(unittest.TestCase):
    def test_motion_sampler_trace_and_checkpoint_resume_are_replayable(self):
        bundle = read_json(DATASET / "bundle.json")["payload"]
        rows = {row["id"]: row for row in bundle["episodes"]}
        episode_id = None
        for candidate_id in sorted(bundle["splits"]["train"]):
            row = rows[candidate_id]
            actions = np.load(DATASET / row["files"]["action"]["path"], mmap_mode="r", allow_pickle=False)
            if motion_candidate_starts(actions, .2, 4):
                episode_id = candidate_id
                break
        self.assertIsNotNone(episode_id, "fixture train partition must contain a horizontal-motion start")

        temporary_root = ROOT / ".runtime/training"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            subset_path = inside(Path(temp) / "subset.json")
            subset = create_sampling_subset_manifest(DATASET, [episode_id], movement_threshold=.2, movement_window=4)
            write_sampling_subset_manifest(subset_path, subset)
            spec = TrainSpec(
                updates=2, batch_size=1, learning_rate=.0001, seed=85101, sampler_seed=85102,
                chunk_size=4, action_steps=1, dim_model=64, encoder_layers=1,
            max_seconds=300, checkpoint_every=1, device="cpu", purpose="development_only",
                resource_scope="manipulation_lab",
                sampling_mode="motion_balanced", movement_threshold=.2, movement_window=4,
                motion_branch_probability=.5, train_subset_manifest=str(subset_path),
            )
            with patch("manipulation_lab.learning.preflight", return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                control = train(Path(temp) / "control", DATASET, spec)
                partial = train(Path(temp) / "paused", DATASET, spec, pause_after=1)
                self.assertEqual(partial["steps"], 1)
                self.assertFalse(partial["complete"])
                resumed = train(Path(temp) / "paused", DATASET, spec, resume=True)
            self.assertTrue(control["complete"])
            self.assertTrue(resumed["complete"])
            a = load_checkpoint(control["checkpoint"])
            b = load_checkpoint(resumed["checkpoint"])
            self.assertEqual(a["model"].keys(), b["model"].keys())
            self.assertEqual(a["identity"], b["identity"])
            self.assertEqual(a["sampling_contract"], b["sampling_contract"])
            self.assertEqual(a["sample_trace"], b["sample_trace"])
            self.assertEqual(a["losses"], b["losses"])
            self.assertEqual(a["sampler"], b["sampler"])
            self.assertEqual(a["optimizer"].keys(), b["optimizer"].keys())
            self._assert_nested_equal(a["optimizer"], b["optimizer"], "optimizer")
            self.assertEqual(len(a["sample_trace"]), 2)
            self.assertEqual(a["model"].keys(), b["model"].keys())
            for name in a["model"]:
                self.assertTrue(np.array_equal(a["model"][name].numpy(), b["model"][name].numpy()), name)
            self.assertTrue(all(row["samples"][0]["episode_id"] == episode_id for row in a["sample_trace"]))
            self.assertTrue(all(row["samples"][0]["branch"] in ("motion", "uniform") for row in a["sample_trace"]))
            for update in a["sample_trace"]:
                sample = update["samples"][0]
                self.assertTrue(0 <= sample["start_frame"] < subset["episodes"][episode_id]["frames"])
                if sample["branch"] == "motion":
                    self.assertIn(sample["start_frame"], subset["candidate_starts"][episode_id])
            trace = read_json(resumed["sampling_trace"])
            self.assertEqual(trace["status"], "complete")
            self.assertEqual(trace["updates_recorded"], 2)
            self.assertEqual(trace["sampling_contract"]["candidate_starts_sha256"], subset["candidate_starts_sha256"])
            report = read_json(resumed["run"] + "/TRAINING_REPORT.json")
            self.assertEqual(report["sampling_trace_sha256"], file_hash(Path(resumed["sampling_trace"])))

    def _assert_nested_equal(self, left, right, path):
        if isinstance(left, dict):
            self.assertIsInstance(right, dict, path)
            self.assertEqual(left.keys(), right.keys(), path)
            for key in left:
                self._assert_nested_equal(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (list, tuple)):
            self.assertIsInstance(right, type(left), path)
            self.assertEqual(len(left), len(right), path)
            for index, (a, b) in enumerate(zip(left, right)):
                self._assert_nested_equal(a, b, f"{path}[{index}]")
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right, err_msg=path)
        elif hasattr(left, "detach"):
            self.assertTrue(np.array_equal(left.detach().cpu().numpy(), right.detach().cpu().numpy()), path)
        else:
            self.assertEqual(left, right, path)


if __name__ == "__main__":
    unittest.main()
