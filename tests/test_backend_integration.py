"""Opt-in short real environment/CPU checks, not a formal rollout."""
import os,unittest,math
@unittest.skipUnless(os.environ.get("SPATIAL_INTEGRATION")=="1","opt-in real integration")
class EnvironmentIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from spatial.backend import RealBackend
        cls.b=RealBackend("cuda")
    @classmethod
    def tearDownClass(cls): cls.b.close()
    def test_reset_factorization(self):
        import numpy as np
        b=self.b; seed=31000
        h={"id":"home","kind":"home","delta":[0.,0.]}
        home=b.truth(b.reset(h,seed))
        for kind in ("object","target","joint"):
            row=b.truth(b.reset({"id":kind,"kind":kind,"delta":[.02,0]},seed))
            expected_block=home["block_xy"]+([.02,0] if kind in ("object","joint") else [0,0])
            expected_target=home["target_xy"]+([.02,0] if kind in ("target","joint") else [0,0])
            np.testing.assert_allclose(row["block_xy"],expected_block,atol=1e-9)
            np.testing.assert_allclose(row["target_xy"],expected_target,atol=1e-9)
        again=b.truth(b.reset(h,seed))
        np.testing.assert_array_equal(home["block_xy"],again["block_xy"])
    def test_full_angle_and_predicate(self):
        import numpy as np
        b=self.b; env=b.env
        b.reset({"id":"home","kind":"home","delta":[0,0]},31000)
        a=env.t_qpos_adr
        env.data.qpos[a:a+2]=env.sign_home_xy
        for angle in (0,6,179,180):
            rad=math.radians(angle)
            env.data.qpos[a+3:a+7]=[math.cos(rad/2),0,0,math.sin(rad/2)]
            b.mj.mj_forward(env.model,env.data)
            truth=b.truth(env.get_observation())
            self.assertAlmostEqual(truth["yaw_error_deg"],angle,places=5)
            self.assertEqual(truth["dxy"]<=.015 and truth["yaw_error_deg"]<=5,angle==0)

if __name__=="__main__": unittest.main()

