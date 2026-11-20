from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from research.skill_recovery import common
from research.angular_supervision import config,features,training,runtime,control


def test_terminal_masks_refuse_invented_unexecuted_actions():
    labels=np.zeros((2,6,2),np.float32);masks=np.zeros_like(labels);masks[0,:1]=1;masks[1,:3]=1
    features.validate_masks(labels,masks,[1,3])
    masks[0,1]=1
    with pytest.raises(ValueError,match='unexecuted'):features.validate_masks(labels,masks,[1,3])


def test_unexecuted_label_values_do_not_change_loss_or_gradients():
    import torch
    from research.masked_terminal_v2.training import _masked_smooth_l1
    pred=torch.ones((1,6,2),requires_grad=True);target=torch.zeros_like(pred);mask=torch.zeros_like(pred);mask[:,:1]=1
    a=_masked_smooth_l1(pred,target,mask,.02);a.backward();gradient=pred.grad.clone();pred.grad.zero_()
    target[:,1:]=10000
    b=_masked_smooth_l1(pred,target,mask,.02);b.backward()
    assert a.item()==b.item() and torch.equal(gradient,pred.grad) and torch.count_nonzero(pred.grad[:,1:])==0


def test_all_three_sampler_cursors_resume_exactly():
    rng=training.ThreeSamplers(6101,100000,200000)
    for stream in (rng.original,rng.late,rng.angular):stream.integers(10,size=17)
    saved=deepcopy(rng.state)
    expected=[stream.integers(200,size=64) for stream in (rng.original,rng.late,rng.angular)]
    restored=training.ThreeSamplers(6101,100000,200000);restored.state=saved
    assert all(np.array_equal(a,stream.integers(200,size=64)) for a,stream in zip(expected,(restored.original,restored.late,restored.angular)))
    with pytest.raises(ValueError,match='three-stream'):restored.state={k:v for k,v in saved.items() if k!='angular'}


def test_source_balancing_does_not_weight_longer_trajectory_more():
    from research.late_supervision.training import late_indices
    source=np.asarray([1]*50+[2]*54)
    idx=late_indices(source,np.random.default_rng(6101),10000)
    assert .48<(source[idx]==1).mean()<.52


def test_wrong_source_optimizer_counter_is_rejected_before_initialization():
    import torch
    bad={'optimizer':{'state':{0:{'step':torch.tensor(3199.)}}},'sampler_rng':{'original':{},'late':{}}}
    with pytest.raises(ValueError,match='source optimizer'):training.initialize(bad,None,None,None,torch)


def decision_fixture():
    cfg={'states':[{'id':'angular_6101'},{'id':'angular_6102'},{'id':'retention'}],
        'seeds':[6101,6102],'models':['control_6101','candidate_6101','control_6102','candidate_6102'],
        'reading_rules':{'angular_local_learning_signal':'pass','angular_local_gain_not_established':'close'}}
    rows=[{'state_id':s['id'],'model':m,'success':m.startswith('candidate') or s['id']=='retention','valid':True,'camera_health_all_valid':True} for s in cfg['states'] for m in cfg['models']]
    return cfg,rows


def test_complete_local_gain_requires_both_states_both_candidates_and_retention():
    cfg,rows=decision_fixture()
    assert config.decide(cfg,rows)['reading']=='angular_local_learning_signal'
    rows[1]['success']=False
    assert config.decide(cfg,rows)['reading']=='angular_local_gain_not_established'
    with pytest.raises(ValueError,match='complete'):config.decide(cfg,rows[:-1])
    cfg,rows=decision_fixture();next(r for r in rows if r['state_id']=='retention' and r['model']=='candidate_6101')['success']=False
    assert config.decide(cfg,rows)['reading']=='angular_local_gain_not_established'


def test_frozen_work_and_time_policy_cannot_change_silently(tmp_path,monkeypatch):
    from research.p1_closeout.contract import digest
    monkeypatch.setattr(config,'RUN',tmp_path)
    monkeypatch.setattr(config,'sources',lambda:{})
    cfg={'sources':{},'inputs':{},'training_updates':800,'episodes':12,'elapsed_time_policy':'advisory'};cfg['digest']=digest(cfg)
    config.validate(cfg)
    cfg['training_updates']=801
    with pytest.raises(ValueError,match='contract drift'):config.validate(cfg)


def test_nominal_time_never_stops_slow_work_but_stop_remains_effective(tmp_path):
    budget=runtime.Budget(tmp_path,.000001);budget.last-=3;budget.tick()
    assert budget.state['spent_seconds']>budget.cap and not (tmp_path/'BUDGET_EXHAUSTED.json').exists()
    (tmp_path/'STOP').write_text('manual')
    with pytest.raises(runtime.Paused):budget.tick()
    assert (tmp_path/'STOP').exists()


@pytest.mark.parametrize('status', ['COMPLETE','PAUSED'])
def test_completed_resume_and_automatic_manual_pause_consumption_refused(tmp_path,monkeypatch,status):
    monkeypatch.setattr(config,'RUN',tmp_path)
    monkeypatch.setattr(control.shared,'status',lambda run:{'status':status,'owner_alive':False,'dispatch_alive':False,'launcher_alive':False})
    if status=='PAUSED':(tmp_path/'STOP').write_text('manual STOP')
    with pytest.raises(ValueError):control.check_resume(False)
    if status=='PAUSED':assert (tmp_path/'STOP').exists()


def test_read_only_monitor_consumes_function_and_arrow_keys():
    from research.p1_closeout.monitor import key_is_quit
    for sequence in ([b'\x00',b'P'],[b'\xe0',b'P'],[b'f'],[b'r'],[b'p']):
        it=iter(sequence);assert not key_is_quit(lambda:next(it))
    assert key_is_quit(lambda:b'q')
