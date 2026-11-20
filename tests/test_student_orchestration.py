"""Control-flow regression tests; no GPU, model loading, or simulation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from spatial.core import ROOT, write_json, read_json
from spatial.student_suite import run_suite, suite_spec

class StudentOrchestrationTests(unittest.TestCase):
    def exercise(self, signal, fail=False):
        with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as directory:
            run=Path(directory)/"run"
            bundle=Path(directory)/"bundle.json"
            write_json(bundle, {"catalog":{}, "train_ids":[]})
            config=suite_spec()
            def train_stub(path,*args,**kwargs):
                if fail:
                    raise RuntimeError("controlled training failure")
                return {"checkpoint":str(path/"best"),"last_checkpoint":str(path/"last")}
            def eval_stub(path,*args,**kwargs):
                return {"successes":3 if signal and path.name=="pilot_eval" else 0}
            with patch("spatial.student_suite.validate_suite",side_effect=lambda c:c), \
                 patch("spatial.student_suite.prepare_local_backbone"), \
                 patch("spatial.student_suite.code_fingerprint",return_value={"f":"mock"}), \
                 patch("spatial.student_suite.resource_fingerprint",return_value={"r":"mock"}), \
                 patch("spatial.student_suite.prepare_bundle",return_value=bundle), \
                 patch("spatial.student_suite.select_ids",return_value=["demo"]), \
                 patch("spatial.student_suite.require_idle"), \
                 patch("spatial.student_suite.train",side_effect=train_stub) as training, \
                 patch("spatial.student_suite.evaluate",side_effect=eval_stub) as evaluation, \
                 patch("spatial.student_suite.loaded_rows",return_value=[]), \
                 patch("spatial.analysis.paired_table",return_value=[]), \
                 patch("spatial.expert_data.collect") as oracle, \
                 patch("spatial.student_suite.summarize_suite"):
                if fail:
                    with self.assertRaisesRegex(RuntimeError,"controlled"):
                        run_suite(run,config,"full",ROOT/"configs/student.json")
                    self.assertFalse((run/"terminal.json").exists())
                    self.assertEqual(read_json(run/"status.json")["status"],"FAILED")
                    evaluation.assert_not_called()
                    oracle.assert_not_called()
                    return
                result=run_suite(run,config,"full",ROOT/"configs/student.json")
                self.assertEqual(oracle.call_count,1)
                self.assertEqual(training.call_count,10 if signal else 1)
                self.assertEqual(evaluation.call_count,12 if signal else 3)
                self.assertEqual(len(result["matrix_skipped"]),0 if signal else 18)
                self.assertEqual(result["status"],"COMPLETE" if signal else "COMPLETE_WITH_LIMITATIONS")
                if signal:
                    matrix=training.call_args_list[1:]
                    self.assertEqual([c.args[3]["seed"] for c in matrix],[101]*3+[202]*3+[303]*3)
                    self.assertTrue(all(c.args[3]["updates"]==5000 for c in matrix))
    def test_learning_signal_runs_all_matrix_nodes(self):
        self.exercise(True)
    def test_no_signal_skips_matrix_but_preserves_diagnostics(self):
        self.exercise(False)
    def test_training_failure_stops_downstream(self):
        self.exercise(False,fail=True)

if __name__=="__main__":
    unittest.main()

