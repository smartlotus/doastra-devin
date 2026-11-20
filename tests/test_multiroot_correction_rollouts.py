"""Pure fake-world regressions: source lookahead, terminal chunks and restart ordering."""
from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np
import pytest
from research.skill_recovery import common
from research.multiroot_correction import config,data,models,rollouts
from research.multiroot_correction.runtime import Ledger
from research.rotation_reference.runner import query_data

@pytest.fixture
def world(monkeypatch):
    image=(np.arange(224*224*3,dtype=np.uint32)%255).astype(np.uint8).reshape(224,224,3)
    def observation():return dict(cam_top=image,cam_side=image,**{n:0. for n in common.STATE_NAMES})
    env=SimpleNamespace(current_step=0,max_steps=1000,mocap_id=0,np_random=np.random.default_rng(1),
        model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.ones((2,4))),
        data=SimpleNamespace(mocap_pos=np.zeros((1,3))))
    b=SimpleNamespace(env=env);success=[1001]
    def integration(_):return np.full(130,env.current_step,dtype=np.float64)
    def step(a):
        env.current_step+=1;env.data.mocap_pos[0,:2]=a
        return observation(),0,env.current_step>=success[0],env.current_step>=1000,{}
    env.step=step
    class World:
        substeps=50
        def __init__(self,backend):pass
        def truth(self):
            hit=env.current_step>=success[0]
            return dict(block_xy=np.array([.2,.095 if hit else 0]),target_xy=np.array([.2,.1]),ee_xy=np.array([.1,.1]),
                joint_state=np.zeros(5),dxy=.005 if hit else .1,yaw_error_deg=1. if hit else 37.,signed_yaw_error_deg=1. if hit else 37.,
                block_yaw=.1,target_yaw=.2,block_z=.03,mocap_xy=env.data.mocap_pos[0,:2].copy())
    def capture(backend,history,**kwargs):
        return dict(integration=integration(b),window=deepcopy(history),current_step=env.current_step,absolute_horizon=1000,
            body_pos=env.model.body_pos.copy(),body_quat=env.model.body_quat.copy(),rng=deepcopy(env.np_random.bit_generator.state))
    def arrays(p):return dict(query_data(p['window']),integration=p['integration'],step=np.asarray(p['current_step']),
        body_pos=p['body_pos'],body_quat=p['body_quat'],rng=np.asarray(json.dumps(p['rng'])))
    def decode(a):
        history=[dict(cam_top=a['cam_top'][i],cam_side=a['cam_side'][i],**{n:float(a['joint_state'][i,j]) for j,n in enumerate(common.STATE_NAMES)}) for i in (0,1)]
        return dict(integration=a['integration'],window=history,current_step=int(a['step']),absolute_horizon=1000,
            body_pos=a['body_pos'],body_quat=a['body_quat'],rng=json.loads(str(a['rng'])))
    def restore(backend,p,charge):
        charge();env.current_step=p['current_step'];env.model.body_pos[:]=p['body_pos'];env.model.body_quat[:]=p['body_quat']
        env.np_random.bit_generator.state=deepcopy(p['rng']);return deepcopy(p['window'])
    monkeypatch.setattr(rollouts,'integration',integration);monkeypatch.setattr(models,'integration',integration)
    monkeypatch.setattr(rollouts.native,'World',World);monkeypatch.setattr(rollouts.native,'capture',capture)
    monkeypatch.setattr(rollouts.native_entry,'capture',capture);monkeypatch.setattr(rollouts.native_entry,'arrays',arrays)
    monkeypatch.setattr(rollouts.native_entry,'from_arrays',decode);monkeypatch.setattr(rollouts.native_entry,'restore',restore)
    monkeypatch.setattr(rollouts,'progress',lambda *a,**k:None)
    calls=[]
    student=SimpleNamespace(predict=lambda h:(calls.append(env.current_step) or np.full((6,2),.15,np.float32)))
    def initial(start):
        env.current_step=start
        return capture(b,[observation(),observation()])
    return b,student,initial,success,calls

def case_fixture(tmp_path,phase,start,limit):
    c=dict(digest='fixture',caps=deepcopy(config.CAPS),phase_caps=deepcopy(config.PHASE_CAPS),
        phase_seconds={p:300. for p in config.PHASE_SECONDS},seconds_cap=15000.,models=list(config.MODELS),
        camera_health=dict(min_std_uint8=1,max_zero_fraction=.99),optimizer_attempts_per_model=225)
    l=Ledger(tmp_path,c);l.phase(phase)
    case=dict(key='fixture_case',phase=phase,start_step=start,limit=limit,root_seed=1,
        endpoint_sha256='head',initial_state_sha256='initial',source_seed=6101,model='candidate_6101')
    return c,l,case

@pytest.mark.parametrize('hit,expected_cut',[(72,False),(73,True)])
def test_entry72_precedes_short_future_success(tmp_path,world,hit,expected_cut):
    b,s,initial,success,calls=world;success[0]=hit;c,l,case=case_fixture(tmp_path,'source',0,78)
    r,a=rollouts.run(c,l,case,initial(0),b,lambda:s,fresh=True)
    assert r['success'] and r['controls']==hit
    cut=common.episode_unit(tmp_path,'cuts',case['key'])
    assert (cut is not None)==expected_cut
    if expected_cut:assert int(cut[1]['step'])==72 and len(a['action_xy'][72:])==1
    assert l.state['actual_live_controls']==hit and l.state['used']['native_restores']==0
    l.close()

def test_absolute1000_terminal_packet_finalizes_without_restoration(tmp_path,world):
    b,s,initial,success,calls=world;c,l,case=case_fixture(tmp_path,'evaluation',990,1000)
    r,a=rollouts.run(c,l,case,initial(990),b,lambda:s)
    assert not r['success'] and r['controls']==10 and calls==[990,996]
    pointer=data.index(tmp_path,case['key']);_,last=common.episode_unit(tmp_path,'roll_chunks',pointer['last_key'])
    assert data.end_packet(last)['current_step']==1000
    import hashlib
    stem=tmp_path/'units/rollouts'/hashlib.sha256(case['key'].encode()).hexdigest()
    stem.with_suffix('.json').unlink()
    used=deepcopy(l.state['used'])
    again,_=rollouts.run(c,l,case,None,None,lambda:pytest.fail('terminal recovery must not predict'))
    assert again==r and l.state['used']==used
    l.close()

def test_chunk_commit_before_index_and_ledger_is_recoverable(tmp_path,world,monkeypatch):
    b,s,initial,success,calls=world;c,l,case=case_fixture(tmp_path,'evaluation',990,1000);packet=initial(990)
    real=data.append_index
    monkeypatch.setattr(data,'append_index',lambda *args:(_ for _ in ()).throw(OSError('fixture interruption')))
    with pytest.raises(OSError):rollouts.run(c,l,case,packet,b,lambda:s)
    assert b.env.current_step==996 and l.state['pending_live'] is not None
    monkeypatch.setattr(data,'append_index',real);data.reconcile_live_index(l);l.reconcile()
    r,a=rollouts.run(c,l,case,packet,b,lambda:s)
    assert r['controls']==10 and l.state['used']['live_controls']==10
    assert calls==[990,996] and l.state['actual_live_controls']==10
    l.close()
