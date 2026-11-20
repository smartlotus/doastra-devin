"""Behavioral fixture tests only: not real MuJoCo/GPU qualification."""
import copy
from types import SimpleNamespace
import unittest
import numpy as np
from research.teacher_state_effect.branch import snapshot,execute_branch

class Data:
    def __init__(self):self.state=np.array([0.,0.,0.]);self.mocap_pos=np.zeros((1,3))
    def __copy__(self):return copy.deepcopy(self)

class Env:
    def __init__(self):
        self.data=Data();self.current_step=636;self.max_steps=1000;self.target_xy=None
        self._obs={'joint':np.zeros(5)};self.mocap_id=0;self.np_random=np.random.default_rng(1)
        self.model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.zeros((2,4)))
    def step(self,action):
        self.data.mocap_pos[0,:2]=action;self.data.state[:2]+=np.asarray(action)*.001
        self.data.state[2]+=1;self.current_step+=1;self._obs={'joint':np.ones(5)*self.data.state[2]}
        if np.array_equal(action,np.array([9,9],dtype=np.float32)):self.data.state[:2]=1
        done=bool(np.linalg.norm(self.data.state[:2]-1)<=.015)
        return self._obs,0,done,self.current_step>=self.max_steps,{}

class Backend:
    def __init__(self):
        self.env=Env()
        def get(model,data,result,sig):result[:]=np.r_[data.state,data.mocap_pos.ravel()]
        self.mj=SimpleNamespace(mjtState=SimpleNamespace(mjSTATE_INTEGRATION=8191),mj_stateSize=lambda model,sig:6,mj_getState=get)
    def truth(self,obs):
        xy=self.env.data.state[:2].copy()
        return {'block_xy':xy,'target_xy':np.ones(2),'ee_xy':self.env.data.mocap_pos[0,:2].copy(),
            'joint_state':obs['joint'].copy(),'dxy':float(np.linalg.norm(xy-1)),
            'yaw_error_deg':0.,'block_yaw':0.,'target_yaw':0.}

class TeacherStateEffectTests(unittest.TestCase):
    def test_full_copy_restores_control_state_and_wrapper_without_alias(self):
        b=Backend();s=snapshot(b);p=np.full((6,2),.2,dtype=np.float32)
        row,a=execute_branch(b,s,p,lambda:None)
        execute_branch(b,s,np.full((6,2),.3,dtype=np.float32),lambda:None)
        row2,a2=execute_branch(b,s,p,lambda:None)
        self.assertEqual(row,row2);self.assertEqual(row['controls'],6)
        for k in a:self.assertTrue(np.array_equal(a[k],a2[k]),k)
        self.assertTrue(np.array_equal(s['data'].state,np.zeros(3)))
    def test_early_success_keeps_only_actually_executed_lanes(self):
        b=Backend();s=snapshot(b);p=np.full((6,2),.2,dtype=np.float32);p[1]=9
        row,a=execute_branch(b,s,p,lambda:None)
        self.assertEqual(row['controls'],2);self.assertTrue(row['short_branch_task_success'])
        self.assertEqual(a['action_xy'].shape,(2,2));self.assertEqual(a['integration'].shape[0],3)
    def test_snapshot_or_model_mutation_refuses_new_branch(self):
        for damage in ('native','model'):
            b=Backend();s=snapshot(b)
            if damage=='native':s['data'].state[0]=10
            else:b.env.model.body_pos[1,0]=10
            with self.assertRaisesRegex(ValueError,'mutated|changed'):
                execute_branch(b,s,np.zeros((6,2),dtype=np.float32),lambda:None)

if __name__=='__main__':unittest.main()
