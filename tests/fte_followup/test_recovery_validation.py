import numpy as np
import pytest
from types import SimpleNamespace
from research.fte_followup.recovery_validation import (
    ARMS,StudentReplan,InstrumentedRecovery,arm_order,physical_initial_state,paired_effect,analyze)


class Student:
    def __init__(self):self.calls=0
    def chunk(self,window):
        self.calls+=1
        return np.zeros((6,2),dtype=np.float32)
    def synchronize(self):pass


def row(seed,success):
    return {'reset_seed':seed,'condition':'home','success':bool(success),'valid':True,
            'stage':'complete' if success else 'rotation_completion','final_dxy':.005 if success else .05,
            'final_yaw_error_deg':2 if success else 30,'teacher_queries':0,'interventions':0,
            'wall_s':1.,'generation_time_s':.1,'planning_latency_ms_max':10.}


def test_sham_has_matched_trigger_and_no_teacher_queries():
    student=Student()
    control=InstrumentedRecovery(student,StudentReplan(student),'student_replan')
    served=[control.chunk([{},{}]) for _ in range(167)]
    assert control.queries==8
    assert student.calls==175
    assert all(np.array_equal(action,np.zeros((6,2))) for action in served)
    assert sum(event['intervention_admitted'] for event in control.events)==8
    assert not any(event['teacher_assistance'] for event in control.events)
    assert all(event['teacher_queries_used']==0 for event in control.events)
    control.begin_episode(22)
    assert control.queries==0 and not control.events


def test_initial_guard_hash_covers_velocity_control_and_solver_state():
    data=SimpleNamespace(qpos=np.zeros(2),qvel=np.zeros(2),act=np.zeros(0),ctrl=np.zeros(2),
                         mocap_pos=np.zeros((1,3)),mocap_quat=np.ones((1,4)),qacc_warmstart=np.zeros(2),time=0.)
    backend=SimpleNamespace(env=SimpleNamespace(data=data,current_step=0,sign_body=0,
                                                model=SimpleNamespace(body_pos=np.zeros((1,3)))))
    first,payload=physical_initial_state(backend)
    data.qvel[0]=.001
    second,_=physical_initial_state(backend)
    assert first!=second
    assert payload['qvel'][0]==0
    data.qvel[0]=0
    data.qacc_warmstart[0]=.001
    assert physical_initial_state(backend)[0]!=first


def test_counterbalanced_order_and_pairing_does_not_follow_row_order():
    assert [arm_order(index)[0] for index in range(3)]==list(ARMS)
    first=[row(1,False),row(2,True)]
    second=[row(2,False),row(1,True)]
    effect=paired_effect(first,second)
    assert effect['candidate_only_wins']==effect['reference_only_wins']==1
    assert effect['difference_pp']==0
    assert effect['exact_two_sided_mcnemar_p']==1
    with pytest.raises(ValueError,match='paired'):
        paired_effect(first,[row(3,True)])


def test_confirmation_gate_requires_gain_against_both_controls():
    baseline=[row(seed,seed<20) for seed in range(40)]
    assistance=[row(seed,seed<28) for seed in range(40)]
    rows={'fte_baseline':baseline,'student_replan_control':baseline,
          'short_teacher_assistance':assistance}
    assert analyze(rows,'screen',40)['registered_signal_passed']
    rows['student_replan_control']=assistance
    assert not analyze(rows,'screen',40)['registered_signal_passed']
    rows['student_replan_control']=baseline[:-1]
    with pytest.raises(ValueError,match='every fixed reset'):
        analyze(rows,'screen',40)


def test_read_only_monitor_does_not_mark_completed_heartbeat_as_stalled(tmp_path):
    import os,time,importlib.util
    from pathlib import Path
    from research.skill_recovery import common
    module_path=Path(__file__).resolve().parents[2]/'scripts/rbc_monitor.py'
    spec=importlib.util.spec_from_file_location('recovery_monitor_check',module_path)
    monitor=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    run=tmp_path/'complete'
    common.write_json(run/'heartbeat.json',{'status':'COMPLETE'})
    past=time.time()-4000
    os.utime(run/'heartbeat.json',(past,past))
    assert not any('STALE' in flag for flag in monitor.status_flags(run))
    common.write_json(run/'heartbeat.json',{'status':'RUNNING'})
    os.utime(run/'heartbeat.json',(past,past))
    assert any('STALE' in flag for flag in monitor.status_flags(run))
