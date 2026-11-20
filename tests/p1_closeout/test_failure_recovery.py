import numpy as np
import pytest
from unittest.mock import patch
from research.failure_recovery import config,control,runner,monitor
from research.angular_supervision.runtime import Paused
from research.skill_recovery import common

def matrix(s=(False,False),t=(True,True)):
    c={'cells':[{'id':'a'},{'id':'b'}],'arms':['student','teacher']}
    rows=[{'cell_id':cell,'arm':arm,'success':values[i],'valid':True,'camera_health_all_valid':True} for i,cell in enumerate(('a','b')) for arm,values in (('student',s),('teacher',t))]
    return c,rows

def test_student_reentry_takes_priority_over_reference_success():
    c,r=matrix(s=(True,False));assert config.decide(c,r)['reading']=='student_reentry_changed'
    assert config.decide(c,r)['automatic_training'] is False

@pytest.mark.parametrize('teachers,label',[((True,True),'both_losses_reference_recoverable'),((True,False),'reference_recovery_mixed'),((False,False),'bounded_reference_recovery_not_demonstrated')])
def test_valid_reference_patterns_preserve_scope(teachers,label):
    c,r=matrix(t=teachers);assert config.decide(c,r)['reading']==label

def test_missing_duplicate_or_unhealthy_never_scientific():
    c,r=matrix()
    for altered in (r[:-1],r[:-1]+[r[0]],[dict(v,camera_health_all_valid=False) if i==0 else v for i,v in enumerate(r)]):
        with pytest.raises(ValueError):config.decide(c,altered)

def test_manual_stop_or_exhaustion_never_automatic_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'RUN',tmp_path/'run');monkeypatch.setattr(common,'ROOT',tmp_path)
    monkeypatch.setattr(control.shared,'status',lambda _:dict(status='PAUSED',owner_alive=False,dispatch_alive=False,launcher_alive=False))
    common.write_json(config.RUN/'evaluation/STOP',{'reason':'manual'})
    with pytest.raises(ValueError,match='manual pause'):control.check_resume(False)
    assert (config.RUN/'evaluation/STOP').exists()
    common.write_json(config.RUN/'evaluation/BUDGET_EXHAUSTED.json',{'reason':'134 used'})
    with pytest.raises(ValueError,match='fixed work exhausted'):control.check_resume(True)
    assert (config.RUN/'evaluation/STOP').exists()

def test_forward_charged_before_failure_and_survives_resume(tmp_path):
    class Broken:
        def chunk(self,_):raise RuntimeError('failed after attempt')
    b=runner.WorkBudget(tmp_path,1);s=runner.CountedStudent(Broken(),b,1)
    with pytest.raises(RuntimeError):s.chunk([])
    assert common.read_json(tmp_path/'budget_ledger.json')['student_forwards']==1
    s2=runner.CountedStudent(Broken(),runner.WorkBudget(tmp_path,1),1)
    with pytest.raises(Paused):s2.chunk([])

def test_archive_fixture_cannot_target_scientific_run(tmp_path,monkeypatch):
    monkeypatch.setattr(common,'ROOT',tmp_path)
    target=tmp_path/'runs/refused_scientific_target'
    with pytest.raises(ValueError,match='engineering only'):runner.evaluate({},target,teacher_factory=lambda:None)
    assert not target.exists()

def test_monitor_displays_real_selected_cell_and_arm_readonly(tmp_path,monkeypatch):
    monkeypatch.setattr(monitor,'prior',lambda _: 'N27 ANGULAR SUPERVISION')
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'current_run':str(tmp_path/'evaluation')})
    common.write_json(tmp_path/'evaluation/heartbeat.json',{'cell_id':'candidate_6101|20300014|cut600','arm':'teacher'})
    before=common.sha256_file(tmp_path/'PIPELINE_STATE.json')
    text=monitor.snapshot(tmp_path)
    assert 'Cell:candidate_6101|20300014|cut600 | Arm:teacher' in text
    assert common.sha256_file(tmp_path/'PIPELINE_STATE.json')==before and not (tmp_path/'STOP').exists()
