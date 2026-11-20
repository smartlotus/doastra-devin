import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation_lab.dataset import build_dataset
from manipulation_lab.runtime import PauseRequested
from manipulation_lab.storage import ROOT, file_hash, inside


class DatasetRecoveryTests(unittest.TestCase):
    def test_partial_conversion_resumes_without_rewriting_committed_arrays(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            out = inside(directory) / "dataset"
            calls = 0
            def stop(_, scope=None):
                nonlocal calls
                calls += 1
                return calls >= 3
            source = ROOT / ".runtime/rehearsals/learning_rgb16"
            with patch("manipulation_lab.dataset.should_stop", side_effect=stop), self.assertRaises(PauseRequested):
                build_dataset([source], out)
            before = {str(p): file_hash(p) for p in out.glob("episodes/*/*.npy")}
            self.assertEqual(len(before), 4)
            # Keep this resume test independent of the main project's operator STOP.
            with patch("manipulation_lab.dataset.should_stop", return_value=False):
                result = build_dataset([source], out, resume=True)
            self.assertEqual(result["accepted"], 16)
            self.assertEqual(before, {p: file_hash(p) for p in before})

    def test_changed_partial_array_is_not_silently_overwritten(self):
        import numpy as np
        base = ROOT / ".runtime/tmp"
        with tempfile.TemporaryDirectory(dir=base) as directory:
            out = inside(directory) / "dataset"
            source = ROOT / ".runtime/rehearsals/learning_rgb16"
            with patch("manipulation_lab.dataset.should_stop", side_effect=[False, False, True]), self.assertRaises(PauseRequested):
                build_dataset([source], out)
            path = next(out.glob("episodes/*/action.npy"))
            values = np.load(path, allow_pickle=False)
            values[0, 0] += .1
            np.save(path, values, allow_pickle=False)
            damaged = file_hash(path)
            # Exercise drift detection without consulting the unrelated operator STOP.
            with patch("manipulation_lab.dataset.should_stop", return_value=False):
                with self.assertRaisesRegex(ValueError, "array drift"):
                    build_dataset([source], out, resume=True)
            self.assertEqual(file_hash(path), damaged)
