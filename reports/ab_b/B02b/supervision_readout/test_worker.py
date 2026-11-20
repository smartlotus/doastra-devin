"""Small CPU fixtures for strict readout identity and residual aggregation."""
import importlib.util
from pathlib import Path
import io
import tarfile
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("supervision_worker", Path(__file__).with_name("worker.py"))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Helpers(unittest.TestCase):
    def test_fit_ignores_only_elapsed_and_rejects_prediction_or_scalar_change(self):
        expected = dict(partitions=dict(train=dict(normalized_predictions_sha256="abc", value=1., elapsed_seconds=2.)),
                        elapsed_seconds=3., optimizer_updates=0)
        actual = dict(partitions=dict(train=dict(normalized_predictions_sha256="abc", value=1., elapsed_seconds=20.)),
                      elapsed_seconds=30., optimizer_updates=0)
        worker.check_fit(actual, expected)
        actual["partitions"]["train"]["normalized_predictions_sha256"] = "changed"
        with self.assertRaises(ValueError):
            worker.check_fit(actual, expected)
        actual["partitions"]["train"].update(normalized_predictions_sha256="abc", value=1.0000000001)
        with self.assertRaises(ValueError):
            worker.check_fit(actual, expected)

    def test_checkpoint_dual_pin_and_duplicate_member_rejection(self):
        body = b"trusted checkpoint fixture"
        name = "endpoints__sample__step_001000.pt"
        endpoint = dict(id="sample", training=dict(checkpoint_path="endpoints/sample/step_001000.pt"),
                        checkpoint=worker.proof(body))
        archive = dict(members=[dict(path=name, **worker.proof(body))])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"archive.tar"
            def write(repeats):
                with tarfile.open(path, "w") as tar:
                    for _ in range(repeats):
                        member = tarfile.TarInfo(name)
                        member.size = len(body)
                        tar.addfile(member, io.BytesIO(body))
            write(1)
            self.assertEqual(worker.checkpoint_bytes(path, archive, endpoint), body)
            endpoint["checkpoint"] = worker.proof(b"different")
            with self.assertRaises(ValueError):
                worker.checkpoint_bytes(path, archive, endpoint)
            endpoint["checkpoint"] = worker.proof(body)
            write(2)
            with self.assertRaises(ValueError):
                worker.checkpoint_bytes(path, archive, endpoint)

    def test_all_ancestor_lane_residuals_are_counted(self):
        errors = np.arange(36, dtype=np.float32).reshape(3, 6, 2)
        summary = worker.summarize(errors, ["a", "b", "a"])
        self.assertEqual(summary["all"]["scalar_xy_elements"], 36)
        self.assertEqual(summary["per_ancestor"]["a"]["scalar_xy_elements"], 24)
        self.assertEqual(sum(row["absolute_xy_error_sum_mm"] for row in summary["per_lane"].values()),
                         summary["all"]["absolute_xy_error_sum_mm"])
        self.assertEqual(summary["all"]["p95_absolute_xy_error_mm"], float(np.percentile(errors, 95)))


if __name__ == "__main__":
    unittest.main()
