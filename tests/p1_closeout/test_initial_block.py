from copy import deepcopy
import numpy as np
import pytest
from research.skill_recovery import common
from research.initial_block import config,runner,control


def test_only_cut_block_is_substituted_and_inputs_are_not_mutated():
    raw=np.zeros((6,2));teacher=np.ones((6,2))
    for step in (0,42,48,54,60,600):
        assert np.array_equal(runner.transform(raw,step,teacher,48),teacher if step==48 else raw)
    assert not raw.any() and teacher.all()
    with pytest.raises(ValueError):runner.transform(raw[:5],48,teacher,48)


def test_action_reconciliation_rejects_a_second_teacher_block():
    steps=np.arange(0,24,6);raw=np.zeros((4,6,2));teacher=np.ones((6,2))
    applied=np.stack([runner.transform(r,int(s),teacher,6) for s,r in zip(steps,raw)])
    a={'captured_replan_steps':steps,'raw_predicted_chunks':raw,'captured_predicted_chunks':applied,'action_xy':applied.reshape(-1,2)}
    assert runner.verify(a,teacher,6)['matches']
    bad=deepcopy(a);bad['captured_predicted_chunks'][2]=teacher
    with pytest.raises(ValueError,match='beyond initial'):runner.verify(bad,teacher,6)
    bad=deepcopy(a);bad['action_xy'][10,0]+=1
    with pytest.raises(ValueError,match='applied/executed'):runner.verify(bad,teacher,6)


def fixture_matrix():
    cfg={'states':[{'id':'a'},{'id':'b'}],'models':['candidate_6101','candidate_6102'],
        'reading_rules':{k:k for k in ('initial_block_sufficient_on_fixed_cases','partial_initial_block_sensitivity','one_initial_block_insufficient')}}
    rows=[{'state_id':c['id'],'model':m,'valid':True,'camera_health_all_valid':True,'success':False} for c in cfg['states'] for m in cfg['models']]
    return cfg,rows


def test_all_fixed_outcomes_are_retained_in_decision():
    cfg,rows=fixture_matrix()
    assert config.decide(cfg,rows)['reading']=='one_initial_block_insufficient'
    rows[0]['success']=True
    assert config.decide(cfg,rows)['reading']=='partial_initial_block_sensitivity'
    for r in rows:r['success']=True
    assert config.decide(cfg,rows)['reading']=='initial_block_sufficient_on_fixed_cases'
    with pytest.raises(ValueError,match='complete'):config.decide(cfg,rows[:-1])


@pytest.mark.parametrize('status', ['COMPLETE','PAUSED'])
def test_completed_and_automatic_manual_pause_resume_refused(tmp_path,monkeypatch,status):
    monkeypatch.setattr(config,'RUN',tmp_path)
    monkeypatch.setattr(control.shared,'status',lambda r:{'status':status,'owner_alive':False,'dispatch_alive':False,'launcher_alive':False})
    if status=='PAUSED':(tmp_path/'STOP').write_text('user pause')
    with pytest.raises(ValueError):control.check_resume(False)
    if status=='PAUSED':assert (tmp_path/'STOP').exists()


def test_teacher_block_refuses_wrong_bank_input_or_raw_slice(tmp_path,monkeypatch):
    inputs={'cam_top':np.ones((2,2,2,3),np.uint8),'cam_side':np.ones((2,2,2,3),np.uint8),'joint_state':np.zeros((2,5),np.float32)}
    raw=np.arange(32,dtype=np.float32).reshape(16,2)
    path=tmp_path/'q.npz';common.atomic_npz(path,**inputs,teacher_raw_chunk=raw,label=raw[1:7])
    row={'input_sha256':runner.arrays_digest(inputs),'physical_sha256':'p','teacher_seed':12,'scheduler':'DDPMScheduler','nfe':100}
    receipt=tmp_path/'q.json';common.write_json(receipt,{'row':row})
    cell={'cut_step':48,'bank_run':'fixed','bank_key':'a','teacher_query':{'query_file':str(path),'query_sha256':common.sha256_file(path),'receipt_file':str(receipt),'input_sha256':row['input_sha256'],'valid_lanes':6}}
    monkeypatch.setattr(runner.common,'episode_unit',lambda *a:({'input_sha256':row['input_sha256'],'physical_sha256':'p'},{}))
    monkeypatch.setattr(runner.n26,'load',lambda:{})
    monkeypatch.setattr(runner,'seed_for',lambda *a:12)
    assert np.array_equal(runner.teacher_block({},cell),raw[1:7])
    cell['teacher_query']['input_sha256']='bad'
    with pytest.raises(ValueError,match='input/physical'):runner.teacher_block({},cell)
    cell['teacher_query']['input_sha256']=row['input_sha256']
    common.atomic_npz(path,**inputs,teacher_raw_chunk=raw,label=raw[:6]);cell['teacher_query']['query_sha256']=common.sha256_file(path)
    with pytest.raises(ValueError,match='raw16'):runner.teacher_block({},cell)


def test_altered_endpoint_is_rejected_before_backend_load(tmp_path):
    path=tmp_path/'endpoint';common.write_json(path/'CHECKPOINT.json',{'current':{'sha256':'changed'}})
    cfg={'models':['candidate_6101'],'endpoints':{'candidate_6101':{'run':str(path),'endpoint_sha256':'frozen'}},'cap_hours':1/30}
    with pytest.raises(ValueError,match='endpoint changed'):runner.execute(cfg,tmp_path/'evaluation')
