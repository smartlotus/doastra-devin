from copy import deepcopy
import numpy as np
import pytest
from research.skill_recovery import common
from research.banked_rotation_extension import policy, control
from research.p1_closeout.runtime import Paused
from research.teacher_reachability.evaluate import reserve_query


def budget_fixture(tmp_path,monkeypatch):
    run=tmp_path/'run';child=run/'evaluation'
    common.write_json(child/'budget_ledger.json',{'spent_seconds':1201.6645,'cap_seconds':1200.,'entries':[{'id':'preserved'}]})
    grant=tmp_path/'grant.json';common.write_json(grant,{'test':True})
    monkeypatch.setattr(policy.config,'RUN',run)
    monkeypatch.setattr(policy,'GRANT',grant)
    monkeypatch.setattr(policy,'load_grant',lambda:{'test':True})
    return child,policy.AdvisoryTimeBudget(child,1/3)


def test_slow_work_keeps_original_elapsed_ledger_without_time_stop(tmp_path,monkeypatch):
    child,budget=budget_fixture(tmp_path,monkeypatch)
    budget.last-=10
    budget.tick()
    result=common.read_json(child/'budget_ledger.json')
    assert result['spent_seconds']>=1211.6645
    assert result['cap_seconds']==1200 and result['entries']==[{'id':'preserved'}]
    assert result['hard_time_cap'] is False and not (child/'BUDGET_EXHAUSTED.json').exists()


def test_manual_stop_remains_effective_after_nominal_time_limit(tmp_path,monkeypatch):
    child,budget=budget_fixture(tmp_path,monkeypatch)
    (child/'STOP').write_text('manual user STOP')
    with pytest.raises(Paused,match='pause requested'):budget.tick()
    assert (child/'STOP').exists() and (child/'PAUSE_REQUEST.json').exists()
    assert common.read_json(child/'budget_ledger.json')['spent_seconds']>=1201.6645


def test_teacher_work_limit_is_still_hard(tmp_path):
    reserve_query(tmp_path,{'max_teacher_calls':1})
    with pytest.raises(Paused,match='teacher query budget'):reserve_query(tmp_path,{'max_teacher_calls':1})
    assert common.read_json(tmp_path/'BUDGET_EXHAUSTED.json')['reason']=='frozen teacher query cap reached'
    assert common.read_json(tmp_path/'teacher_query_ledger.json')['attempted_calls']==1


@pytest.mark.parametrize('field,value',[
    ('direct_user_authorization',''),('policy','hard_time_cap'),('teacher_calls_cap',999),
    ('episodes',9),('continuation_steps',401),('original_contract_digest','different')])
def test_policy_cannot_silently_change_identity_work_or_authority(tmp_path,monkeypatch,field,value):
    verification=tmp_path/'verified.json';common.write_json(verification,{'status':'PASS'})
    cfg={'digest':'original','max_teacher_calls':288,'episodes':8,'continuation_steps':400}
    monkeypatch.setattr(policy,'sources',lambda:{'adapter.py':'pinned'})
    grant={'schema':'n26-advisory-time-addendum-v1','run':str(policy.config.RUN),'original_contract_digest':'original',
        'policy':'elapsed_time_advisory','direct_user_authorization':'explicit human override',
        'teacher_calls_cap':288,'episodes':8,'continuation_steps':400,'adapter_sources':{'adapter.py':'pinned'},
        'verification_file':str(verification),'verification_sha256':common.sha256_file(verification)}
    policy.validate_grant(grant,cfg)
    grant[field]=value
    with pytest.raises(ValueError):policy.validate_grant(grant,cfg)


def test_stale_running_state_is_observed_as_dead_without_rewriting_it(tmp_path,monkeypatch):
    run=tmp_path/'run';common.write_json(run/'DISPATCH.json',{'pid':12,'created':99.,'log':'retained.log'})
    state={'status':'RUNNING','owner_alive':False,'dispatch_alive':False,'launcher_alive':False}
    monkeypatch.setattr(control.config,'RUN',run)
    monkeypatch.setattr(control.shared,'status',lambda run:deepcopy(state))
    monkeypatch.setattr(control,'base_snapshot',lambda run:'RUNNING')
    result=control.snapshot()
    assert 'WORKER_EXITED' in result and '288 teacher attempts' in result
    assert state['status']=='RUNNING' and not (run/'PIPELINE_STATE.json').exists()


@pytest.mark.parametrize('status,stops,message',[
    ('COMPLETE',[],'completed N26'),('PAUSED',['manual STOP'],'manual STOP retained')])
def test_resume_refuses_completed_work_and_preserves_manual_stop(tmp_path,monkeypatch,status,stops,message):
    from contextlib import nullcontext
    monkeypatch.setattr(control.config,'RUN',tmp_path/'run')
    monkeypatch.setattr(control.config,'load',lambda:{})
    monkeypatch.setattr(control.config,'validate',lambda cfg:None)
    monkeypatch.setattr(control.common,'worker_session',lambda *a,**kw:nullcontext())
    monkeypatch.setattr(control.shared,'status',lambda run:{'status':status,'owner_alive':False,'dispatch_alive':False,'launcher_alive':False})
    monkeypatch.setattr(control,'stopped',lambda:stops)
    with pytest.raises(ValueError,match=message):control.authorize_and_resume('explicit user request')
    assert not (tmp_path/'run/PIPELINE_STATE.json').exists()
