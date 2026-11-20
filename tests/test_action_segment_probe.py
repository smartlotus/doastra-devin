from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
from research import action_segment_probe as p
from research.skill_recovery import common
from research.synchronized_visual_capture.ledger import UnknownWork


def test_exact_first_and_tail_provenance():
    e=np.arange(12,dtype=np.float32).reshape(6,2)*.001+.12;s=e+.01
    a=p.mixed(e,s,'expert_first');b=p.mixed(e,s,'expert_tail')
    np.testing.assert_array_equal(a[0],e[0]);np.testing.assert_array_equal(a[1:],s[1:])
    np.testing.assert_array_equal(b[0],s[0]);np.testing.assert_array_equal(b[1:],e[1:])
    np.testing.assert_array_equal(e,np.arange(12,dtype=np.float32).reshape(6,2)*.001+.12)


@pytest.mark.parametrize('bad',[np.ones((6,2),np.float32),np.ones((6,2),np.float64),np.ones((5,2),np.float32)])
def test_rejects_clipping_and_changed_interface(bad):
    good=np.full((6,2),.15,np.float32)
    with pytest.raises(ValueError):p.mixed(bad,good,'expert_tail')


def configuration(key='x'):
    return dict(digest='d',caps=p.CAPS,seconds_cap=300,cases=[dict(key=key)],case_controls={key:6},
                camera_health=dict(min_std_uint8=1,max_zero_fraction=.99))


def test_atomic_six_action_unit_counts_actual_work_and_lane_sources(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'RUN',tmp_path)
    image=(np.arange(224*224*3,dtype=np.uint32)%255).astype(np.uint8).reshape(224,224,3)
    def obs():return dict(cam_top=image,cam_side=image,**{n:0. for n in common.STATE_NAMES})
    env=SimpleNamespace(current_step=300,mocap_id=0,data=SimpleNamespace(mocap_pos=np.zeros((1,3))))
    def step(action):
        env.current_step+=1;env.data.mocap_pos[0,:2]=action
        return obs(),0,False,False,{}
    env.step=step;backend=SimpleNamespace(env=env)
    class World:
        substeps=50
        def __init__(self,b):pass
        def truth(self):return dict(block_xy=np.array([.2,.0]),target_xy=np.array([.2,.1]),ee_xy=np.array([.1,.1]),
            joint_state=np.zeros(5),dxy=.1,yaw_error_deg=37.,signed_yaw_error_deg=37.)
    packet=dict(integration=np.full(130,300.),window=[obs(),obs()])
    truth=World(backend).truth();expert={k:np.stack([v,v]) for k,v in truth.items()}
    expert['action_xy']=np.full((6,2),.15,np.float32);student=dict(prediction=np.full((6,2),.16,np.float32))
    monkeypatch.setattr(p,'sources',lambda seed:(packet,expert,student,{}))
    monkeypatch.setattr(p.native,'restore',lambda b,packet,charge:deepcopy(packet['window']))
    monkeypatch.setattr(p.native,'World',World)
    monkeypatch.setattr(p,'integration',lambda b:np.full(130,env.current_step,dtype=np.float64))
    c=configuration();case=dict(key='x',seed=6101,mode='expert_first',proposal_sha256='source')
    ledger=p.Ledger(tmp_path,c);row=p.unit(c,case,backend,ledger)
    assert row['controls']==6 and row['last_step']==306
    assert ledger.state['used']['controls']==6 and ledger.state['used']['substeps']==300
    assert ledger.state['used']['rendered_pairs']==7 and ledger.state['used']['native_restores']==1
    assert ledger.state['pending'] is None and ledger.state['committed']['x']==6
    _,a=common.episode_unit(tmp_path,'interventions','x')
    np.testing.assert_array_equal(a['action_xy'],p.mixed(expert['action_xy'],student['prediction'],'expert_first'))
    assert a['joint_state'].shape==(8,5) and a['physical_joint_state'].shape==(7,5)
    ledger.close()


def test_unknown_physical_work_never_replays(tmp_path):
    c=configuration();ledger=p.Ledger(tmp_path,c);ledger.begin('x',0);ledger.control();ledger.close()
    resumed=p.Ledger(tmp_path,c)
    with pytest.raises(UnknownWork):resumed.reconcile(lambda key:None)
    assert resumed.state['used']['controls']==1
    resumed.close()


def test_pause_boundary_does_not_consume_restore_or_actions(tmp_path):
    ledger=p.Ledger(tmp_path,configuration());(tmp_path/'STOP').write_text('pause')
    with pytest.raises(p.Paused):ledger.boundary()
    assert not any(ledger.state['used'].values())
    ledger.close()


def test_committed_unit_reconciles_without_second_physical_charge(tmp_path):
    ledger=p.Ledger(tmp_path,configuration());ledger.begin('x',0)
    for _ in range(6):ledger.control()
    ledger.reconcile(lambda key:6)
    assert ledger.state['committed']['x']==6 and ledger.state['used']['controls']==6
    assert ledger.state['pending'] is None
    ledger.close()
