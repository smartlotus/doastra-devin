from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from research.in_situ_relabel import config,evaluate,control
from research.p1_closeout.runtime import Paused
from research.skill_recovery import common


def fixture(monkeypatch):
    cfg=deepcopy(config.load());cfg['query_cap']=36;cfg['digest']='engineering-fixture'
    calls=[]
    class Backend:
        def __init__(self,*_):pass
        def close(self):pass
    class Student:
        def __init__(self):self.teacher=SimpleNamespace(_server=SimpleNamespace(backend=Backend()))
        def chunk(self,window):return np.ones((6,2),dtype=np.float32)
        def synchronize(self):pass
    class Teacher:
        def raw(self,window):
            window[0]['cam_top'][:]=0
            return np.arange(32,dtype=np.float32).reshape(16,2)/1000,7
        def close(self):pass
    def trajectory(backend,student,**kw):
        calls.append(kw['reset_seed']);img=np.arange(768,dtype=np.uint8).reshape(16,16,3)
        window=[{'cam_top':img.copy(),'cam_side':img.copy(),**{k:0. for k in common.STATE_NAMES}} for _ in range(2)]
        chunk=student.chunk(window)
        kw['on_replan']({'step':0,'chunk':chunk,'window':window,'truth':{'dxy':.1,'yaw_error_deg':30.},'contact_now':False})
        assert np.array_equal(window[0]['cam_top'],img)
        return {'reset_seed':kw['reset_seed'],'valid':True,'success':False,'steps':6},{'action_xy':chunk}
    monkeypatch.setattr(evaluate,'bound_release',lambda b:b.close())
    return cfg,calls,dict(backend_factory=Backend,student_factory=Student,teacher_factory=Teacher,trajectory=trajectory,guard_factory=lambda b,_:b)


def test_full_collection_resume_skips_committed_models_and_preserves_labels(tmp_path,monkeypatch):
    cfg,calls,kw=fixture(monkeypatch)
    with pytest.raises(Paused):evaluate.execute(cfg,tmp_path/'relabel',stop_after=1,**kw)
    spent=common.read_json(tmp_path/'relabel/budget_ledger.json')['spent_seconds']
    result=evaluate.execute(cfg,tmp_path/'relabel',**kw)
    assert len(calls)==6 and result['episodes']==6
    assert result['teacher_query_ledger']['attempted_calls']==6
    assert common.read_json(tmp_path/'relabel/budget_ledger.json')['spent_seconds']>=spent
    for row in result['rows']:
        q=row['queries'][0]
        with np.load(tmp_path/'relabel'/q['file']) as data:
            assert np.array_equal(data['label'],data['teacher_raw_chunk'][1:7])
            assert data['joint_state'].shape==(2,5)
    def refuse(*_):raise AssertionError('completed run must not load models')
    kw.update(student_factory=refuse,backend_factory=refuse,teacher_factory=refuse)
    assert evaluate.execute(cfg,tmp_path/'relabel',**kw)['reading']==result['reading']


def test_interrupted_attempts_are_counted_without_overwrite(tmp_path,monkeypatch):
    cfg,calls,kw=fixture(monkeypatch)
    class Failure:
        def raw(self,window):raise RuntimeError('injected inference failure')
        def close(self):pass
    kw['teacher_factory']=Failure
    with pytest.raises(RuntimeError):evaluate.execute(cfg,tmp_path/'relabel',**kw)
    assert common.read_json(tmp_path/'relabel/teacher_query_ledger.json')['attempted_calls']==1
    _,_,kw=fixture(monkeypatch)
    result=evaluate.execute(cfg,tmp_path/'relabel',**kw)
    assert result['teacher_query_ledger']['attempted_calls']==7
    assert result['rows'][0]['queries'][0]['attempt']==2


def test_persistent_caps_and_bad_camera(tmp_path,monkeypatch):
    cfg,calls,kw=fixture(monkeypatch);cfg['phase_caps']['approach']=2
    assert evaluate.reserve_query(tmp_path,cfg,'approach')==1
    assert evaluate.reserve_query(tmp_path,cfg,'approach')==2
    assert evaluate.reserve_query(tmp_path,cfg,'approach') is None
    changed=deepcopy(cfg);changed['query_cap']=99
    with pytest.raises(ValueError):evaluate.query_ledger(tmp_path,changed)
    inner=SimpleNamespace(chunk=lambda _:pytest.fail('black camera reached student'))
    server=evaluate.HealthyStudent(inner,cfg['camera_health'])
    with pytest.raises(ValueError):server.chunk([{'cam_top':np.zeros((4,4,3)), 'cam_side':np.zeros((4,4,3))}]*2)


def test_resume_refuses_live_owner_complete_and_exhausted(tmp_path,monkeypatch):
    cfg={'run':str(tmp_path),'cap_hours':.5}
    monkeypatch.setattr(config,'validate',lambda _:None)
    monkeypatch.setattr(control,'dispatch',lambda *_:pytest.fail('must not dispatch'))
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'FAILED'})
    monkeypatch.setattr(control,'status',lambda _: {'owner_alive':True,'dispatch_alive':False,'launcher_alive':False,'status':'FAILED'})
    with pytest.raises(ValueError,match='alive'):control.resume(tmp_path,cfg,'fixture')
    monkeypatch.setattr(control,'status',lambda _: {'owner_alive':False,'dispatch_alive':False,'launcher_alive':False,'status':'COMPLETE'})
    with pytest.raises(ValueError,match='complete'):control.resume(tmp_path,cfg,'fixture')
    monkeypatch.setattr(control,'status',lambda _: {'owner_alive':False,'dispatch_alive':False,'launcher_alive':False,'status':'FAILED'})
    common.write_json(tmp_path/'BUDGET_EXHAUSTED.json',{})
    with pytest.raises(ValueError,match='exhausted'):control.resume(tmp_path,cfg,'fixture')


def test_stop_preserves_committed_receipts(tmp_path,monkeypatch):
    cfg,calls,kw=fixture(monkeypatch)
    (tmp_path/'STOP').write_text('human stop')
    with pytest.raises(Paused):evaluate.execute(cfg,tmp_path/'relabel',**kw)
    assert calls==[] and (tmp_path/'STOP').read_text()=='human stop'
