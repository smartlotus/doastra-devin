"""Counterexamples for the separately recomputed CPU result adapter."""
import copy
import importlib.util
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import analyze_cpu as analysis
def local(name):
    spec = importlib.util.spec_from_file_location("motion_fixture_"+name,Path(__file__).with_name(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = local("worker")
test_worker = local("test_worker")


class ResultFixtures(unittest.TestCase):
    def test_source_prediction_and_previous_target_substitution_are_rejected(self):
        data,body,spec = test_worker.MotionFixtures().dataset()
        data["ancestor"] = np.asarray(["a"+str(i%28) for i in range(1168)])
        data["anchor"] = (np.arange(1168)//28)*6
        labels = data["labels"]
        stream = io.BytesIO()
        raw = dict(window_indices=np.arange(1168),ancestor=data["ancestor"],anchor=data["anchor"],partition=data["partition"],
            normalized_predictions=labels.copy(),physical_predictions_m=labels.copy(),physical_labels_m=labels.copy(),
            absolute_xy_error_mm=labels.astype(np.float64))
        np.savez_compressed(stream,**raw)
        body = stream.getvalue()
        for row in spec["prediction_sources"][0]["readouts"]:
            row["raw_arrays"] = dict(path="fixture.npz",**worker.proof(body))
        here = Path(__file__).resolve()
        parent = here.parents[5]/"ab_b_local_20261110"
        with tempfile.TemporaryDirectory(prefix="motion-analysis-CPU-FIXTURE-",dir=parent) as temporary:
            output = Path(temporary)
            with patch.object(worker,"source_arrays",return_value=data),patch.object(worker,"pinned_members",return_value={"fixture.npz":body}):
                result = worker.run(spec,output,time.monotonic()+10)
            sources = [(row,copy.deepcopy(raw)) for row in spec["prediction_sources"][0]["readouts"]]
            output_body = (output/"MOTION_READOUT.npz").read_bytes()
            self.assertTrue(analysis.check_arrays(result,output_body,sources)["all_summary_rows_recomputed"])
            sources[0][1]["physical_predictions_m"][0,0,0] = .1
            with self.assertRaisesRegex(ValueError,"predictions or actual executed labels"):
                analysis.check_arrays(result,output_body,sources)
            sources[0][1]["physical_predictions_m"][0,0,0] = 0
            with np.load(io.BytesIO(output_body),allow_pickle=False) as source:
                substituted = {k:source[k] for k in source.files}
            substituted["previous_teacher_target_m"][29,0] = .1
            buffer = io.BytesIO()
            np.savez_compressed(buffer,**substituted)
            result["raw_arrays"] = dict(path="MOTION_READOUT.npz",**worker.proof(buffer.getvalue()))
            with self.assertRaisesRegex(ValueError,"baseline/missingness"):
                analysis.check_arrays(result,buffer.getvalue(),sources)


if __name__ == "__main__":
    unittest.main()
