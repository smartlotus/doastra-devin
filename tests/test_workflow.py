import unittest,tempfile,copy
from pathlib import Path
from spatial.core import default_config,validate_config,conditions,write_json,read_json
from spatial.workflow import jobs_for, verify_records, run_jobs, choose_confirmation
from spatial.runtime import check_runtime, validate_demo_manifest

class WorkflowTests(unittest.TestCase):
    def test_counts(self):
        c=default_config()
        self.assertEqual(len(jobs_for("nano",c)),16)
        self.assertEqual(len(jobs_for("baseline",c)),240)
        self.assertEqual(len(jobs_for("scan",c)),1520)
        self.assertEqual(len(jobs_for("mechanism",c)),520)
    def test_seed_leak(self):
        c=default_config(); c["confirmation"]["seed_base"]=32000
        with self.assertRaises(ValueError): validate_config(c)
    def test_no_launch_training(self):
        c=default_config(); c["run_training"]=True
        with self.assertRaises(ValueError): validate_config(c)
    def test_confirmation_deterministic_no_peeking(self):
        rows=[{"condition":c["id"],"variant":v,"success":1,"valid":True,"seed":32000,"repeat":0}
              for c in conditions() for v in ("act_a2","diffusion")]
        first=choose_confirmation(rows,.8,7)
        self.assertEqual(first,choose_confirmation(list(reversed(rows)),.8,7))
        self.assertEqual(len(first),7)
        self.assertIn("home",first)
    def test_missing_resource_not_faked(self):
        result=validate_demo_manifest(None)
        self.assertEqual(result["status"],"NOT_READY")
        self.assertFalse(result["training_started"])
    def test_engine_fail_resume_and_zero_success(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            c=default_config(); jobs=jobs_for("nano",c)[:3]
            class Backend:
                def __init__(self, fail=False): self.fail=fail; self.calls=0
                def episode(self,job,max_steps):
                    self.calls+=1
                    if self.fail and self.calls==2: raise ValueError("injected contract fault")
                    n=3
                    arrays={"t":np.arange(n+1)*.1,"action_xy":np.zeros((n,2)),
                            "block_xy":np.zeros((n+1,2)),"target_xy":np.ones((n+1,2))*.25,
                            "block_yaw":np.zeros(n+1),"target_yaw":np.zeros(n+1),
                            "ee_xy":np.zeros((n+1,2)),"joint_state":np.zeros((n+1,5)),
                            "dxy":np.ones(n+1)*(.125**.5),
                            "yaw_error_deg":np.zeros(n+1),"coverage":np.zeros(n+1)}
                    row={"steps":n,"success":False,"valid":True,"initial_success":False,
                         "wall_s":.01,"final_dxy":.125**.5,"final_yaw_error_deg":0.}
                    return row,arrays
            with self.assertRaises(ValueError): run_jobs(root,jobs,Backend(True),3,100)
            second=Backend(); run_jobs(root,jobs,second,3,100)
            self.assertEqual(second.calls,2)
            gate=verify_records(root,jobs)
            self.assertEqual(gate["verdict"],"PASS")
            self.assertEqual(gate["successes"],0)
            (root/"episodes"/(jobs[0]["key"]+".json")).unlink()
            self.assertEqual(verify_records(root,jobs)["verdict"],"FAIL")

if __name__=="__main__": unittest.main()

