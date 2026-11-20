import unittest,tempfile
from pathlib import Path
import numpy as np
from spatial.expert import expert_config,validate_expert_config,pose_cost,contact_primitives,quality_gate
class ExpertTests(unittest.TestCase):
    def test_config(self):
        c=expert_config(); validate_expert_config(c)
        c["max_action_delta"]=float("nan")
        with self.assertRaises(ValueError): validate_expert_config(c)
    def test_cost_pose(self):
        self.assertAlmostEqual(pose_cost(np.array([.25,0]),0,np.array([.25,0]),0),0)
        self.assertGreater(pose_cost(np.array([.25,0]),np.pi,np.array([.25,0]),0),.01)
    def test_contact_primitives(self):
        rows=contact_primitives(np.array([.25,0]),0,np.array([.27,.01]),.2,expert_config())
        self.assertGreater(len(rows),10)
        for approach,end in rows:
            self.assertEqual(np.shape(approach),(2,))
            self.assertTrue(np.isfinite(end).all())
    def test_success_alone_insufficient(self):
        c=expert_config()
        trace={"t":np.arange(4)*.1,"action_xy":np.zeros((3,2)),
               "dxy":np.zeros(4),"yaw_error_deg":np.zeros(4)}
        verdict=quality_gate(trace,{"initial_success":True,"replay_max_error":0},c)
        self.assertFalse(verdict["accepted"])
        self.assertIn("initial_success",verdict["reasons"])
if __name__=="__main__":unittest.main()

