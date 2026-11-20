import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from manipulation_lab.runner import rehearse, report
from manipulation_lab.runtime import Blocked, RunLock
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import ROOT, atomic_write, file_hash, inside, read_json, write_json


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".runtime/rehearsals"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.base = Path(self.temp.name)
        # Tests must not inspect or clear a live operator marker. The scope keyword is part
        # of the production signature; the branch-local STOP file still decides every stop.
        self.stop_patch = patch("manipulation_lab.runner.should_stop",
                                side_effect=lambda p, scope=None: (Path(p) / "STOP").exists())
        self.preflight_patch = patch("manipulation_lab.runner.preflight", return_value={"test": True})
        self.stop_patch.start()
        self.preflight_patch.start()

    def tearDown(self):
        self.preflight_patch.stop()
        self.stop_patch.stop()
        self.temp.cleanup()

    def run_quiet(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return rehearse(*args, **kwargs)

    def test_real_step_pause_resume_matches_uninterrupted(self):
        control, paused = self.base / "control", self.base / "paused"
        kwargs = {"seeds": [700000, 700001], "max_seconds": 120}
        self.run_quiet(control, **kwargs)
        first = self.run_quiet(paused, pause_after=30, **kwargs)
        self.assertEqual(first["complete"], 0)
        checkpoint = paused / "checkpoint_000.npz"
        with np.load(checkpoint, allow_pickle=False) as data:
            prefix = {k: data[k].copy() for k in data.files if k.startswith("h_")}
        self.assertTrue((paused / "STOP").exists())
        resumed = self.run_quiet(paused, resume=True, clear_stop=True, **kwargs)
        self.assertEqual(resumed["complete"], 2)
        self.assertEqual(resumed["successes"], 2)
        for index in (0, 1):
            with np.load(control / f"episodes/{index:03d}/trace.npz", allow_pickle=False) as a, np.load(paused / f"episodes/{index:03d}/trace.npz", allow_pickle=False) as b:
                for key in a.files:
                    if a[key].dtype.kind in "USb":
                        np.testing.assert_array_equal(a[key], b[key])
                    else:
                        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-10)
                if index == 0:
                    for key, data in prefix.items():
                        np.testing.assert_array_equal(data, b[key[2:]][:len(data)])
        old = file_hash(paused / "episodes/000/trace.npz")
        with patch("manipulation_lab.env.CubeEnv", side_effect=AssertionError("Completed run must not load environment")):
            self.run_quiet(paused, resume=True, **kwargs)
        self.assertEqual(file_hash(paused / "episodes/000/trace.npz"), old)

    def test_identity_and_budget_drift_refused(self):
        run = self.base / "identity"
        self.run_quiet(run, seeds=[700000], pause_after=10)
        for kwargs in ({"spec": TaskSpec(task="cube_lift")}, {"max_seconds": 121}, {"seeds": [700001]}):
            options = {"seeds": [700000], "resume": True, **kwargs}
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.run_quiet(run, **options)

    def test_corrupt_trace_or_forged_success_refused(self):
        run = self.base / "corrupt"
        self.run_quiet(run, seeds=[700000])
        path = run / "episodes/000/episode.json"
        receipt = read_json(path)
        receipt["success"] = False
        write_json(path, receipt, replace=True)
        with self.assertRaisesRegex(ValueError, "Success"):
            report(run)
        receipt["success"] = True
        write_json(path, receipt, replace=True)
        with open(run / "episodes/000/trace.npz", "ab") as out:
            out.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "checksum"):
            report(run)

    def test_containment_no_overwrite_and_writer_exclusion(self):
        with self.assertRaises(ValueError):
            inside(ROOT.parent / "outside")
        path = self.base / "write.json"
        write_json(path, {"first": True})
        with self.assertRaises(FileExistsError):
            write_json(path, {"first": False})
        self.assertTrue(read_json(path)["first"])
        with RunLock(self.base / "one"):
            with self.assertRaises(Blocked):
                with RunLock(self.base / "two"):
                    pass

    def test_render_refuses_unknown_process_ownership(self):
        from manipulation_lab.runtime import preflight
        with patch("manipulation_lab.runtime.process_inventory", return_value=[{"pid": 123, "command": None}]):
            with self.assertRaises(Blocked):
                preflight(render=True)

    def test_exhausted_budget_does_not_restart(self):
        run = self.base / "budget"
        self.run_quiet(run, seeds=[700000], pause_after=10)
        write_json(run / "elapsed.json", {"seconds": 121}, replace=True)
        with patch("manipulation_lab.env.CubeEnv", side_effect=AssertionError("Budget already spent")):
            result = self.run_quiet(run, seeds=[700000], resume=True, clear_stop=True)
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["complete"], 0)
