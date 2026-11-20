import os,unittest,time
import numpy as np
@unittest.skipUnless(os.environ.get("SPATIAL_INTEGRATION")=="1","opt-in physics integration")
class ExpertPhysicsTests(unittest.TestCase):
    def test_plan_does_not_mutate_live_world(self):
        from spatial.expert import ExpertWorld,ShootingExpert,expert_config
        w=ExpertWorld()
        try:
            w.reset({"id":"home","kind":"home","delta":[0.,0.]},41000)
            before=w.snapshot()
            c=expert_config();c["max_candidates"]=4
            planner=ShootingExpert(w,c);plan,cost=planner.plan(time.monotonic()+30,1)
            self.assertTrue(len(plan)>0)
            np.testing.assert_array_equal(before,w.snapshot())
            branch=w.restore_trial(before)
            w.advance(branch,plan[0])
            expected=branch.qpos.copy()
            w.advance(w.data,plan[0])
            np.testing.assert_allclose(w.data.qpos,expected,atol=1e-10)
        finally:w.close()

    def test_matches_existing_control_semantics(self):
        from spatial.expert import ExpertWorld
        from spatial.backend import RealBackend
        w=ExpertWorld(); b=RealBackend("cuda")
        try:
            condition={"id":"target_x_p020","kind":"target","delta":[.02,0.]}
            w.reset(condition,41004); b.reset(condition,41004)
            np.testing.assert_allclose(w.data.qpos,b.env.data.qpos,atol=1e-12)
            for action in ([.145,0.],[.15,.005],[.16,.005]):
                w.advance(w.data,action); b.env.step(action)
                np.testing.assert_allclose(w.data.qpos,b.env.data.qpos,atol=1e-9)
        finally:w.close();b.close()
if __name__=="__main__":unittest.main()


