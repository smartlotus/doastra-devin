"""Evidence-verifier regression cases use synthetic records, never research results."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from spatial.core import ROOT,write_json,atomic_bytes,digest,file_hash
from spatial.student_suite import verify_suite,suite_spec,plan

class EvidenceTests(unittest.TestCase):
    def check(self,mutation=None):
        with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as d:
            run=Path(d);c=suite_spec();code={"f":"frozen"}
            stages=plan(c,"smoke")
            identity={"scope":"student","mode":"smoke","config":c,"code":code}
            if mutation=="plan":stages=stages[:-1]
            write_json(run/"manifest.json",{"identity":identity,"stage_plan":stages})
            write_json(run/"terminal.json",{"mode":"smoke","status":"COMPLETE","learning_signal":None,
                       "matrix_skipped":["eval_nano"] if mutation=="skip" else []})
            bundle=run/"prepare/bundle.json";write_json(bundle,{})
            write_json(run/"prepare/gate.json",{"verdict":"PASS","bundle":str(bundle),"hash":file_hash(bundle)})
            training={"code":code};write_json(run/"train_nano/manifest.json",training)
            cp=run/"train_nano/checkpoints/step_000150"
            write_json(run/"train_nano/terminal.json",{"updates":150,"trained":True,"status":"COMPLETE",
                       "identity_hash":digest(training),"checkpoint":str(cp),"last_checkpoint":str(cp)})
            jobs=[{"key":str(i)} for i in range(2 if mutation=="count" else 3)]
            write_json(run/"eval_nano/jobs.json",jobs)
            write_json(run/"eval_nano/manifest.json",{"jobs_hash":digest(jobs),"code":code})
            gate={"verdict":"PASS","expected":3,"observed":3,"valid":3,"successes":0}
            write_json(run/"eval_nano/gate.json",dict(gate,jobs_hash=digest(jobs)))
            report=run/"report";atomic_bytes(report/"report.md",b"synthetic")
            atomic_bytes(report/"matrix_summary.csv",b"")
            write_json(run/"report_pointer.json",{"directory":str(report)})
            with patch("spatial.student_suite.verify_checkpoint",return_value={"identity_hash":digest(training),"step":150}), \
                 patch("spatial.workflow.verify_records",return_value=gate):
                if mutation:
                    with self.assertRaises(ValueError):verify_suite(run)
                else:self.assertEqual(verify_suite(run)["verdict"],"PASS")
    def test_complete_evidence(self):self.check()
    def test_truncated_plan_rejected(self):self.check("plan")
    def test_truncated_jobs_rejected(self):self.check("count")
    def test_illegal_skip_rejected(self):self.check("skip")

if __name__=="__main__":unittest.main()

