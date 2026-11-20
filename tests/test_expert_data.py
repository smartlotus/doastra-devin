import unittest
import numpy as np
from spatial.expert import expert_config,quality_gate
from spatial.expert_data import collection_config,collection_jobs

def valid_trace():
    n=20
    t={"t":np.arange(n+1)*.1,"action_xy":np.tile([.14,0.],(n,1)),
       "mocap_xy":np.tile([.14,0.],(n+1,1)),
       "block_xy":np.tile([.25,0.],(n+1,1)),"target_xy":np.tile([.25,0.],(n+1,1)),
       "block_yaw":np.zeros(n+1),"target_yaw":np.zeros(n+1),
       "joint_state":np.zeros((n+1,5)),"block_z":np.full(n+1,.015),
       "dxy":np.zeros(n+1),"yaw_error_deg":np.zeros(n+1),
       "cam_top":np.zeros((n+1,224,224,3),dtype=np.uint8),
       "cam_side":np.zeros((n+1,224,224,3),dtype=np.uint8)}
    t["block_xy"][0,0]+=.03;t["dxy"][0]=.03
    # Motion followed by a stable terminal hold, not an entirely idle trajectory.
    t["action_xy"][:9,0]=np.linspace(.141,.149,9)
    t["mocap_xy"][1:10,0]=t["action_xy"][:9,0]
    return t

class ExpertDataTests(unittest.TestCase):
    def test_collection_counts_and_disjoint_seeds(self):
        jobs=collection_jobs(collection_config())
        self.assertEqual(len(jobs),248)
        groups={s:{j["seed"] for j in jobs if j["split"]==s} for s in ("train","validation","test")}
        self.assertEqual(len(groups["train"]),172)
        self.assertFalse(groups["train"]&groups["validation"])
        self.assertFalse(groups["train"]&groups["test"])
        self.assertFalse(groups["validation"]&groups["test"])
    def test_good_trace_and_reject_mutations(self):
        c=expert_config(); m={"initial_success":False,"capture_rgb":True,"replay_max_error":0.}
        t=valid_trace()
        self.assertTrue(quality_gate(t,m,c)["accepted"])
        t["action_xy"][0,0]=.35
        self.assertFalse(quality_gate(t,m,c)["accepted"])
        t=valid_trace();t["dxy"][-1]=.1
        self.assertFalse(quality_gate(t,m,c)["accepted"])
        t=valid_trace();del t["cam_top"]
        self.assertFalse(quality_gate(t,m,c)["accepted"])
    def test_replay_required(self):
        m={"initial_success":False,"capture_rgb":True,"replay_max_error":1e-3}
        self.assertIn("replay_unverified",quality_gate(valid_trace(),m,expert_config())["reasons"])
if __name__=="__main__":unittest.main()

