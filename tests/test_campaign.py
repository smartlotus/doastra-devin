import unittest,tempfile,contextlib,io
from pathlib import Path
from unittest.mock import patch
from spatial.core import default_config,write_json,read_json
from spatial.campaign import execute_campaign, verify_identity, verify_complete

class CampaignTests(unittest.TestCase):
    def test_end_to_end_resume(self):
        from spatial.backend import FakeBackend
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); config=default_config()
            for s in ("baseline","scan","mechanism","confirmation"):
                config[s]["count"]=1; config[s]["repeats"]=1
            config["confirmation"]["max_conditions"]=2
            identity={"config":config,"resources":{},"code":{},"backend":"test"}
            run=root/"run"
            with contextlib.redirect_stdout(io.StringIO()):
                result=execute_campaign(run,config,identity,FakeBackend(),root=root,plots=False)
                self.assertEqual(result["status"],"COMPLETE_WITH_RESOURCE_LIMITATION")
                self.assertTrue((run/"FINAL_REPORT.md").exists())
                self.assertEqual(read_json(run/"demo_resources.json")["status"],"NOT_READY")
                result2=execute_campaign(run,config,identity,FakeBackend(),root=root,plots=False)
                self.assertEqual(result,result2)
                self.assertEqual(verify_complete(run)["verdict"],"PASS")
                (run/"scan"/"jobs.json").unlink()
                self.assertEqual(verify_complete(run)["verdict"],"FAIL")
    def test_resume_rejects_drift(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            write_json(p/"manifest.json",{"identity":{"a":1}},root=p)
            with self.assertRaises(ValueError): verify_identity(p,{"a":2})


    def test_expert_workflow_branch(self):
        from spatial.backend import FakeBackend
        from spatial.expert_data import collection_config
        from spatial.core import digest
        # execute_campaign containment-checks the stand-in project root against the real project, so
        # the temporary root has to live inside it - the convention tests/test_n3.py already uses.
        # Under the OS default temp this case errors with "Output escapes project", which says
        # nothing about the branch under test.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'.runtime') as t,\
                contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); c=default_config()
            for stage in ("baseline","scan","mechanism","confirmation"):
                c[stage]["count"]=1; c[stage]["repeats"]=1
            c["confirmation"]["max_conditions"]=1
            spec=collection_config(); p=root/"expert.json";write_json(p,spec,root=root)
            c["expert_collection"]=str(p)
            identity={"config":c,"code":{},"resources":{},"backend":"real","expert_spec_hash":digest(spec)}
            def mock_collect(path,jobs,config,**kw):
                return {"accepted":len(jobs),"dataset":str(root/"mock_dataset.json")}
            with patch("spatial.expert_data.collect",side_effect=mock_collect) as collector:
                with patch("spatial.campaign.validate_demo_manifest",return_value={"status":"NOT_READY"}):
                    out=execute_campaign(root/"run",c,identity,FakeBackend(),root=root,plots=False)
            self.assertEqual(collector.call_count,2)
            self.assertEqual(len(collector.call_args_list[0].args[1]),4)
            self.assertEqual(len(collector.call_args_list[1].args[1]),248)
            self.assertIn("expert_qualification",out["stages"])
            self.assertEqual(out["stages"][-1],"expert_collection")
if __name__=="__main__": unittest.main()






