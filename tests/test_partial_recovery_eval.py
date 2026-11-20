from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from research import partial_recovery_eval as ev
from research.skill_recovery import common


def test_reading_requires_both_cuts_both_seeds_and_retention():
    rows=[dict(model=m,state_id=s,success=m.startswith('candidate') or s=='retention870')
          for m in ev.MODELS for s in ('recovery_0','recovery_1','retention870')]
    assert ev.reading(rows)['reading']=='DEVELOPMENT_RECOVERY_AND_KNOWN_RETENTION_SIGNAL'
    next(r for r in rows if r['model']=='candidate_6102' and r['state_id']=='retention870')['success']=False
    assert ev.reading(rows)['control_only_retention_loss']
    assert ev.reading(rows)['reading']=='DEVELOPMENT_RECOVERY_NOT_ESTABLISHED'
    with pytest.raises(ValueError):ev.reading(rows[:-1])


def test_unknown_physical_block_refuses_replay(tmp_path,monkeypatch):
    c=dict(digest='d',caps=ev.CAPS,cap_seconds=1800);ledger=ev.Ledger(tmp_path,c)
    ledger.begin_block(dict(key='x',cut_step=300),300,306,'continuations')
    monkeypatch.setattr(ev,'load_checkpoint',lambda *a:None)
    with pytest.raises(ValueError,match='no free replay'):ledger.reconcile_block(c)
    ledger.close()


def test_partial_success_commit_reconciles_exact_charged_actions(tmp_path,monkeypatch):
    c=dict(digest='d',caps=ev.CAPS,cap_seconds=1800);ledger=ev.Ledger(tmp_path,c)
    ledger.begin_block(dict(key='x',cut_step=300),300,306,'continuations')
    for _ in range(3):ledger.reserve('controls')
    common.episode_unit(tmp_path,'continuations','x',row=dict(last_step=303),arrays=dict(x=np.ones(1)))
    monkeypatch.setattr(ev,'load_checkpoint',lambda *a:None)
    ledger.reconcile_block(c)
    assert ledger.state['pending_block'] is None and ledger.state['controls']==3
    ledger.close()


@pytest.mark.parametrize('success_step,expected_controls,expected_queries',[(995,5,1),(1001,10,2)])
def test_continuation_first_hit_or_absolute_horizon(tmp_path,monkeypatch,success_step,expected_controls,expected_queries):
    monkeypatch.setattr(ev,'RUN',tmp_path)
    image=(np.arange(224*224*3,dtype=np.uint32)%255).astype(np.uint8).reshape(224,224,3)
    def obs():return dict(cam_top=image,cam_side=image,**{n:0. for n in common.STATE_NAMES})
    env=SimpleNamespace(current_step=990,mocap_id=0,data=SimpleNamespace(mocap_pos=np.zeros((1,3))))
    def step(a):
        env.current_step+=1;env.data.mocap_pos[0,:2]=a
        return obs(),0,env.current_step>=success_step,env.current_step>=1000,{}
    env.step=step;backend=SimpleNamespace(env=env)
    def truth(*a):return dict(block_xy=np.zeros(2),target_xy=np.zeros(2),ee_xy=np.zeros(2),joint_state=np.zeros(5),
                              dxy=.01 if env.current_step>=success_step else .1,yaw_error_deg=1.,signed_yaw_error_deg=1.)
    monkeypatch.setattr(ev.branch,'truth',truth)
    monkeypatch.setattr(ev.branch,'integration',lambda b:np.full(130,env.current_step,dtype=np.float64))
    import research.control_induced_transfer.runtime as runtime
    monkeypatch.setattr(runtime,'integration',ev.branch.integration)
    monkeypatch.setattr(ev.native_entry,'restore',lambda b,p,charge:(charge() or [obs(),obs()]))
    monkeypatch.setattr(ev.native_entry,'capture',lambda *a,**k:dict())
    monkeypatch.setattr(ev,'load_checkpoint',lambda *a:None)
    monkeypatch.setattr(ev,'checkpoint',lambda *a:None)
    monkeypatch.setattr(ev,'progress',lambda *a,**k:None)
    c=dict(digest='d',caps=ev.CAPS,cap_seconds=1800,endpoints={'control_6101':dict(sha256='weights')},
           camera_health=dict(min_std_uint8=1,max_zero_fraction=.99))
    ledger=ev.Ledger(tmp_path,c)
    student=SimpleNamespace(predict=lambda history:np.ones((6,2),np.float32)*.2)
    case=dict(key='control_6101|x',id='x',cut_step=990)
    r=ev.continuation(c,case,'control_6101',{},backend,student,ledger)
    assert r['controls']==expected_controls and len(r['query_executions'])==expected_queries
    assert r['success']==(success_step<=1000)
    assert ledger.state['controls']==expected_controls and ledger.state['pending_block'] is None
    assert ledger.state['queries']==expected_queries
    ledger.close()
