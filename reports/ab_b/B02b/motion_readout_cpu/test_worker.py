"""Synthetic CPU parser/denominator fixtures; never scientific evidence."""
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import worker


class MotionFixtures(unittest.TestCase):
    def test_notebook_has_explicit_python_kernel(self):
        import cpu_entry
        metadata = cpu_entry.notebook_metadata()
        self.assertEqual(metadata["kernelspec"]["name"],"python3")
        self.assertEqual(metadata["kernelspec"]["language"],metadata["language_info"]["name"])

    def test_fixed_excursion_bins_and_unavailable_baseline_denominator(self):
        labels = np.zeros((3,6,2),dtype=np.float32)
        labels[1,:,0] = np.arange(6)*.001
        labels[2,:,0] = np.arange(6)*.005
        excursion,bins = worker.stratify(labels)
        np.testing.assert_array_equal(bins,[0,1,2])
        data = dict(labels=labels,previous=np.zeros((3,2),dtype=np.float32),baseline_valid=np.asarray([False,True,True]),
                    partition=np.asarray(["train"]*3),ancestor=np.asarray(["a"]*3))
        cells = worker.cells(np.zeros_like(labels,dtype=np.float64),data,bins)
        self.assertEqual(cells[0]["windows"],1)
        self.assertEqual(cells[0]["held_previous_teacher_target_windows"],0)
        self.assertIsNone(cells[0]["held_previous_teacher_target_mae_mm"])
        self.assertEqual(sum(c["windows"] for c in cells),3)

    def dataset(self,corrupt=False):
        labels = np.zeros((1168,6,2),dtype=np.float32)
        partition = np.asarray(["train"]*945+["validation"]*223)
        data = dict(labels=labels,previous=np.zeros((1168,2),dtype=np.float32),baseline_valid=np.arange(1168)>=28,
                    ancestor=np.asarray(["a"+str(i%28) for i in range(1168)]),anchor=np.arange(1168)*6,partition=partition)
        order = np.arange(1168)
        if corrupt:
            order[1] = 0
        stream = io.BytesIO()
        np.savez_compressed(stream,window_indices=order,ancestor=data["ancestor"],anchor=data["anchor"],partition=partition,
            normalized_predictions=labels,physical_predictions_m=labels,physical_labels_m=labels,absolute_xy_error_mm=labels.astype(np.float64))
        body = stream.getvalue()
        fit = dict(partitions={p:dict(normalized_predictions_sha256=worker.proof(labels[partition==p].tobytes())["sha256"],
                                     physical_abs_xy_error_sum_mm=0.) for p in ("train","validation")})
        reads = [dict(id=f"{seed}-{recipe}",seed=seed,recipe=recipe,raw_arrays=dict(path="fixture.npz",**worker.proof(body)),fit=fit)
                 for seed in (954111001,954111002) for recipe in ("parent1000","constant1500","lower_rate1500")]
        return data,body,dict(prediction_sources=[dict(readouts=reads)])

    def test_all_six_archived_readouts_and_baseline_missingness(self):
        data,body,spec = self.dataset()
        parent = Path(__file__).resolve().parents[5]/"ab_b_local_20261110"
        # Exact workspace-owned fixture root, not a real run or receipt path.
        with tempfile.TemporaryDirectory(prefix="motion-CPU-FIXTURE-",dir=parent) as temporary:
            with patch.object(worker,"source_arrays",return_value=data),patch.object(worker,"pinned_members",return_value={"fixture.npz":body}):
                result = worker.run(spec,Path(temporary),time.monotonic()+10)
        self.assertEqual(result["cached_readout_windows"],7008)
        self.assertEqual(result["baseline_available_windows"],1140)
        self.assertEqual(result["baseline_unavailable_anchor0_windows"],28)
        self.assertEqual(len(result["readouts"]),6)

    def test_duplicate_cached_window_refused(self):
        data,body,spec = self.dataset(corrupt=True)
        with patch.object(worker,"source_arrays",return_value=data),patch.object(worker,"pinned_members",return_value={"fixture.npz":body}):
            with self.assertRaisesRegex(ValueError,"all cached window"):
                worker.run(spec,Path("unused-CPU-FIXTURE"),time.monotonic()+10)


if __name__ == "__main__":
    unittest.main()
