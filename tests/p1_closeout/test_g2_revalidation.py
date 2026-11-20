"""Image/action guards, read-only dashboard, and independent-model continuation."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from research.g2_revalidation import config,worker,control,monitor
from research.g2_diagnostic import control as shared
from research.skill_recovery import common,cycle_control


def test_black_camera_is_technical_error():
    with pytest.raises(worker.InputInvalid,match='flat/black'): worker.image_stats(np.zeros((8,8,3),dtype='uint8'))
    with pytest.raises(worker.InputInvalid,match='RGB uint8'): worker.image_stats(np.zeros((8,8,3),dtype='float32'))
    valid=np.arange(192,dtype='uint8').reshape(8,8,3)
    assert worker.image_stats(valid)['range']==191


def test_historical_target_guard_catches_observed_45mm_anomaly():
    assert worker.check_target([.143,.005],[.143,.005],.1)==0
    with pytest.raises(worker.InputInvalid,match='differs'): worker.check_target([.098,.027],[.143,.005],.1)
    with pytest.raises(worker.InputInvalid,match='nonfinite'):worker.check_target([np.nan,0],[0,0],.1)


def test_two_model_jobs_have_independent_run_identities():
    cfg={'digest':'root','diagnostic':{'states':20,'train_seeds':[6101,6102],'episodes':240},
         'revalidation':{'budget_per_model_hours':1.}}
    a=config.model_cfg(cfg,6101);b=config.model_cfg(cfg,6102)
    assert a['digest']!=b['digest'] and a['diagnostic']['episodes']==b['diagnostic']['episodes']==120
    assert cfg['diagnostic']['train_seeds']==[6101,6102]
    with pytest.raises(ValueError):config.model_cfg(cfg,6103)


def test_dashboard_is_read_only_and_does_not_claim_negative_science(tmp_path,monkeypatch):
    monkeypatch.setattr(monitor.config,'PLAN',tmp_path/'plan')
    common.write_json(tmp_path/'plan/CONTRACT.json',{'diagnostic':{'episodes':240}})
    run=tmp_path/'not-launched'
    output=monitor.snapshot(run,80)
    assert '等待发车' in output and '0/240' in output and '逐模型/条件结果' in output
    assert not run.exists()
    assert all(monitor.width(line)<=80 for line in output.splitlines())
    for key in (b'f',b'p',b'r',b'F'):
        assert not monitor.key_is_quit(lambda:key)
    for prefix in (b'\xe0',b'\x00'):
        stream=iter([prefix,b'P']);assert not monitor.key_is_quit(lambda:next(stream))
    assert monitor.key_is_quit(lambda:b'q')


def test_dashboard_marks_failed_input_and_preserves_denominator(tmp_path,monkeypatch):
    monkeypatch.setattr(monitor.config,'PLAN',tmp_path/'plan')
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'TECHNICAL_VALIDATION_FAILED'})
    common.write_json(tmp_path/'RESULT.json',{'detail':{'error':'flat camera'}})
    out=monitor.snapshot(tmp_path,100)
    assert '输入核验失败' in out and 'flat camera' in out and '0/240' in out


def test_dashboard_dead_ready_dispatch_is_not_reported_as_running(tmp_path):
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'READY'})
    output=monitor.snapshot(tmp_path,100)
    assert '派发退出' in output and '实验未启动' in output and '0/240' in output


def test_resume_retains_completed_first_model(tmp_path,monkeypatch):
    # Adapt shared controls without changing their files; restore module aliases after the test.
    for name in ('config','dispatch','run_worker','write_state'):
        monkeypatch.setattr(shared,name,getattr(shared,name))
    monkeypatch.setattr(config,'RUN',tmp_path)
    monkeypatch.setattr(config,'validate',lambda *_:None)
    monkeypatch.setattr(config,'load',lambda:{'digest':'root'})
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'PAUSED','contract_digest':'root',
                      'stages':{'model_6101':{'status':'COMPLETE','sha256':'retained'}}})
    cycle_control.request_pause(tmp_path,note='isolated fixture')
    def main(args):
        shared.start({'digest':'root'},tmp_path,'resume','fixture')
        return common.read_json(tmp_path/'PIPELINE_STATE.json')['stages']['model_6101']['sha256']
    monkeypatch.setattr(shared,'main',main)
    assert control.main(['resume'])=='retained'


def test_complete_child_cannot_be_reused_with_missing_units(tmp_path):
    cfg={'digest':'root','diagnostic':{'arms':list(config.ARMS),'states':1,'train_seeds':[6101],
                                    'reset_payload':{'resets':[{'seed':1,'initial_state_sha256':'one'}]}},
         'revalidation':{'budget_per_model_hours':1.}}
    with pytest.raises(ValueError,match='incomplete'):control.verify_child(cfg,tmp_path,6101)


def test_preflight_failure_never_dispatches_policy_episode(tmp_path,monkeypatch):
    import spatial.backend
    monkeypatch.setattr(worker,'ResetGuard',lambda backend,expected:backend)
    class Backend:
        def __init__(self,*args):
            self.torch=SimpleNamespace(manual_seed=lambda _:None,cuda=SimpleNamespace(manual_seed_all=lambda _:None))
        def reset(self,*args):return {'cam_top':np.zeros((8,8,3),dtype='uint8'),'cam_side':np.zeros((8,8,3),dtype='uint8')}
        def close(self):pass
    class Server:
        def __init__(self):self.teacher=SimpleNamespace(conditioning=lambda _:np.ones(2,dtype='float32'))
        def chunk(self,window):self.teacher.conditioning(window);return np.zeros((6,2),dtype='float32')
        def close(self):pass
        def synchronize(self):pass
    monkeypatch.setattr(spatial.backend,'RealBackend',Backend)
    monkeypatch.setattr(worker.long_term,'fte_server',lambda *_:Server())
    monkeypatch.setattr(worker.runner,'execute',lambda *_args,**_kwargs:(_ for _ in ()).throw(AssertionError('policy episode launched')))
    cfg={'digest':'parent','diagnostic':{'train_seeds':[6101],'states':1,'reset_payload':{'resets':[{'seed':1,'initial_state_sha256':'one'}]}},
         'revalidation':{'budget_per_model_hours':1.,'rgb_min_dynamic_range':2,'initial_action_tolerance_mm':.1,
                         'golden_actions':{'6101':{'1':[0,0]}}}}
    result=worker.execute(cfg,tmp_path,6101)
    assert result['status']=='TECHNICAL_VALIDATION_FAILED' and not result['policy_failure_recorded']
    assert not list((tmp_path/'units/diagnostic').glob('*.json'))
    assert common.read_json(tmp_path/'INPUT_CHECK.json')['status']=='TECHNICAL_VALIDATION_FAILED'
    assert len(list(tmp_path.glob('FAILED_INPUT_*.npz')))==1


def test_full_observed_worker_keeps_renderer_and_commits_telemetry(tmp_path,monkeypatch):
    import spatial.backend
    counters={'backend':0,'backend_closed':0,'server':0,'server_closed':0}
    class Backend:
        def __init__(self,*args):
            counters['backend']+=1
            self.torch=SimpleNamespace(manual_seed=lambda _:None,cuda=SimpleNamespace(manual_seed_all=lambda _:None))
            self.env=SimpleNamespace(model=SimpleNamespace(body=lambda _:SimpleNamespace(id=1)))
            self.ee=2
        def reset(self,*args):
            image=np.arange(192,dtype='uint8').reshape(8,8,3)
            return {'cam_top':image,'cam_side':image.copy()}
        def truth(self,obs):return {'dxy':.1}
        def close(self):counters['backend_closed']+=1
    class Server:
        def __init__(self):
            counters['server']+=1
            self.teacher=SimpleNamespace(conditioning=lambda _:np.ones(2,dtype='float32'))
        def chunk(self,window):
            self.teacher.conditioning(window)
            return np.zeros((6,2),dtype='float32')
        def close(self):counters['server_closed']+=1
        def synchronize(self):pass
    monkeypatch.setattr(spatial.backend,'RealBackend',Backend)
    monkeypatch.setattr(worker,'ResetGuard',lambda backend,_:backend)
    monkeypatch.setattr(worker.runner,'ResetGuard',lambda backend,_:backend)
    monkeypatch.setattr(worker.long_term,'fte_server',lambda *_:Server())
    monkeypatch.setattr(worker.rollout,'_contact_flags',lambda *_:[False])
    def trajectory(backend,probe,*,reset_seed,on_replan,**kwargs):
        obs=backend.reset(None,reset_seed); actions=[]
        for step in (0,6):
            actions.append(probe.chunk([obs,obs]));on_replan({'step':step})
        return {'reset_seed':reset_seed,'steps':12,'valid':True,'success':True,'stage':'complete'}, {
            'action_xy':np.concatenate(actions),'block_xy':np.zeros((13,2)),
            'dxy':np.r_[.1,np.ones(12)*.01],'yaw_error_deg':np.zeros(13)}
    monkeypatch.setattr(worker.rollout,'trajectory',trajectory)
    cfg={'digest':'fixture','runtime_sources':{'isolated':'fixed'},'diagnostic':{
        'train_seeds':[6101,6102],'states':1,'arms':list(config.ARMS),'rms_mm':2.,'noise_streams':{'a':91001,'b':91002},
        'reset_payload':{'resets':[{'seed':1,'initial_state_sha256':'one'}]},'registered_initial_hashes':{'1':'one'}},
        'revalidation':{'budget_per_model_hours':1.,'rgb_min_dynamic_range':2,'initial_action_tolerance_mm':.1,
                        'golden_actions':{'6101':{'1':[0,0]}}}}
    result=worker.execute(cfg,tmp_path,6101)
    assert result['status']=='COMPLETE' and result['total_episodes']==6
    assert counters=={'backend':1,'backend_closed':1,'server':1,'server_closed':1}
    assert worker.rollout.trajectory is trajectory
    assert len(list((tmp_path/'units/diagnostic').glob('*.json')))==6
    for receipt in (tmp_path/'units/diagnostic').glob('*.json'):
        saved=common.episode_unit(tmp_path,'diagnostic',common.read_json(receipt)['key'])
        assert len(saved[1]['cam_top_sha256'])==2 and len(saved[1]['conditioning_norm'])==2
    assert common.read_json(tmp_path/'INPUT_CHECK.json')['status']=='PASS'
    assert common.read_json(tmp_path/'budget_ledger.json')['spent_seconds']>0
