"""Body-specific evidence must not substitute robot motion for block motion."""
import copy
import unittest
import worker


class PhysicalFixtures(unittest.TestCase):
    def data(self):
        names = ["world","target_mocap","Base","Rotation_Pitch","Upper_Arm","Lower_Arm","Wrist_Pitch_Roll","Fixed_Jaw","Moving_Jaw","T_block","T_sign"]
        mapping = dict(nbody=11,ngeom=3,nsite=2,body_names=names,geom_names=["floor","jaw","block"],geom_bodyid=[0,7,9],
                       site_names=["T_block_anchor","T_sign_anchor"],site_bodyid=[9,10])
        records = []
        for i in range(13):
            p = [[0.,0.,0.] for _ in range(11)];p[7][0] = i*.001
            records.append(dict(step=i,time=i*.1,before_state_sha256="1"*64,after_state_sha256="1"*64,
                body_xpos=p,body_xquat=[[1.,0.,0.,0.] for _ in range(11)],site_xpos=[[0.,0.,0.],[.1,0.,0.]],contacts=[]))
        return records,mapping

    def test_robot_moves_while_block_stays_fixed_without_sampled_contact(self):
        records,mapping = self.data()
        result = worker.motion(records,mapping)
        self.assertAlmostEqual(result["body_motion"]["7"]["sampled_path_length_mm"],12.)
        self.assertEqual(result["body_motion"]["9"]["max_translation_from_reset_mm"],0.)
        self.assertEqual(result["sampled_block_robot_contact_states"],0)
        self.assertEqual(result["block_final_goal_xy_distance_mm"],100.)

    def test_block_robot_contact_is_separate_from_block_floor(self):
        records,mapping = self.data()
        records[3]["contacts"] = [dict(geom1=0,geom2=2,dist=0.)]
        records[5]["contacts"] = [dict(geom1=1,geom2=2,dist=-.001)]
        result = worker.motion(records,mapping)
        self.assertEqual(result["sampled_block_contact_states"],2)
        self.assertEqual(result["sampled_block_robot_contact_states"],1)
        records[7]["after_state_sha256"] = "2"*64
        with self.assertRaisesRegex(ValueError,"mutation"):
            worker.motion(records,mapping)


if __name__ == "__main__":
    unittest.main()
