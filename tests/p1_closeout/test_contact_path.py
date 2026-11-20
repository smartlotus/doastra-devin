import numpy as np
import pytest
from research.contact_path import forces,runner,config

def test_native_gravity_support_verifies_geom_sign_and_frame_transform():
    check=forces.gravity_check()
    assert check['status']=='PASS' and check['support_force_world_N'][2]>9
    frame=np.eye(3);local=np.array([2,3,4,0,0,1.]);pos=np.array([1,0,0]);com=np.zeros(3)
    f,t=forces.world_wrench(frame,local,True,pos,com)
    opposite,other=forces.world_wrench(frame,local,False,pos,com)
    assert np.array_equal(f,-opposite) and np.array_equal(t,-other) and t[2]==4

def test_robot_and_block_subtrees_remain_disjoint():
    parents=np.array([0,0,1,2,1,0,5]);root,bodies=forces.robot_root(parents,3,5)
    assert root==1 and bodies=={1,2,3,4} and forces.subtree(parents,5)=={5,6}

def test_opposing_same_substep_contacts_cancel_before_absolute_angular_impulse():
    a={'efc_address':np.array([0,1,2]),'block_force_world':np.ones((3,3)),'block_moment_world':np.array([[0,0,4],[0,0,-4],[0,0,2]]),
       'action_index':np.array([600,600,601]),'substep':np.array([1,1,1]),'goal_unit_xy':np.tile([1,0],(3,1)),
       'trajectory_yaw_error_deg':np.ones(603),'trajectory_dxy':np.ones(603)*.02}
    result=runner.summarize(a,.01)
    assert result['absolute_angular_impulse_Nms']==.02 and result['signed_angular_impulse_Nms']==.02
    assert result['absolute_individual_contact_angular_impulse_Nms']==.1 and result['peak_robot_contact_moment_Nm']==2

def test_registered_profile_requires_active_contacts_and_both_rotation_orderings():
    cfg={'selection':[{'id':x} for x in ('candidate_6101','candidate_6102','reference_teacher_source')],
       'reading_rules':{x:x for x in ('contact_rotation_profile','contact_profile_unresolved')}}
    s={x:{'active_contact_samples':2,'absolute_angular_impulse_Nms':1.,'max_yaw_error_deg':1.} for x in ('candidate_6101','candidate_6102','reference_teacher_source')}
    s['candidate_6101'].update(absolute_angular_impulse_Nms=2.,max_yaw_error_deg=16.)
    assert config.decide(cfg,s)['reading']=='contact_rotation_profile'
    s['candidate_6101']['active_contact_samples']=0
    assert config.decide(cfg,s)['reading']=='contact_profile_unresolved'
    with pytest.raises(ValueError):config.decide(cfg,{})
