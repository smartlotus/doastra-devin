import copy,io,tempfile,unittest,contextlib,os
from pathlib import Path
from unittest.mock import patch
from spatial.core import ROOT,default_config,validate_config,inside,write_json,read_json
from spatial.backend import FakeBackend
from spatial.workflow import jobs_for,run_jobs,load_record,verify_records
from spatial.campaign import execute_campaign
from spatial.runtime import Paused

class SafetyTests(unittest.TestCase):
    def test_budget_does_not_execute(self):
        with tempfile.TemporaryDirectory() as t:
            class Forbidden:
                def episode(self,*args): raise AssertionError("budget must stop before episode")
            with self.assertRaises(Paused):
                run_jobs(Path(t),jobs_for("nano",default_config()),Forbidden(),3,0)
    def test_metadata_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); jobs=jobs_for("nano",default_config())[:1]
            run_jobs(p,jobs,FakeBackend(),3,10)
            file=p/"episodes"/(jobs[0]["key"]+".json")
            row=read_json(file); row["variant"]="diffusion"
            write_json(file,row,root=p,overwrite=True)
            self.assertEqual(verify_records(p,jobs)["verdict"],"FAIL")
    def test_trace_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); jobs=jobs_for("nano",default_config())[:1]
            run_jobs(p,jobs,FakeBackend(),3,10)
            row=read_json(p/"episodes"/(jobs[0]["key"]+".json"))
            (p/row["trace"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError): load_record(p,jobs[0])
    def test_final_check_failure_not_complete(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            p=Path(t); c=default_config()
            def fail(): raise ValueError("source drift")
            with patch("spatial.campaign.report_stage",return_value=[]),self.assertRaises(ValueError):
                execute_campaign(p,c,{"scope":"nano","backend":"test"},FakeBackend(),root=p,nano_only=True,final_check=fail)
            self.assertFalse((p/"terminal.json").exists())
            self.assertEqual(read_json(p/"status.json")["status"],"FAILED")
    def test_mechanism_cannot_unpair_scan(self):
        c=default_config(); c["mechanism"]["seed_base"]=35000
        with self.assertRaises(ValueError): validate_config(c)
    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t); root=base/"project"; outside=base/"external"
            root.mkdir(); outside.mkdir()
            try: (root/"link").symlink_to(outside,target_is_directory=True)
            except OSError: self.skipTest("Host does not permit symlink creation")
            with self.assertRaises(ValueError): inside(root,root/"link"/"out.json")

if __name__=="__main__": unittest.main()


