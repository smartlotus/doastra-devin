import unittest
import numpy as np
from research.paired_action.config import select_cut
from research.local_policy_edit.model import Patch

class PairTests(unittest.TestCase):
    def test_selection_priority_and_positive_cut(self):
        a={'replan_steps':np.array([0,6,12]),'yaw_error_deg':np.ones(13)*8,'dxy':np.ones(13)*.1,'ee_block_contact':np.zeros(12)}
        a['dxy'][0]=0;a['ee_block_contact'][0]=1
        self.assertEqual(select_cut(a),(6,'contact'))
        a['dxy'][12]=.02;self.assertEqual(select_cut(a),(12,'near'))
        a['dxy'][:]=.1;a['ee_block_contact'][:]=0;self.assertEqual(select_cut(a),(6,'approach'))
    def test_full_residual_preserves_terminal_mask(self):
        bank={'mean':np.zeros(2),'scale':np.ones(2),'old_z':np.zeros((1,2)),'new_z':np.ones((1,2)),
              'delta_6101':np.ones((1,6,2)),'masks':np.array([[[1],[1],[1],[0],[0],[0]]])}
        out,info=Patch(bank,6101).apply(np.zeros(2),np.zeros((6,2),dtype=np.float32),'ungated')
        self.assertTrue(np.array_equal(out[:3],np.ones((3,2))));self.assertTrue(np.array_equal(out[3:],np.zeros((3,2))))
        self.assertEqual(info['weight'],1.)

if __name__=='__main__':unittest.main()
