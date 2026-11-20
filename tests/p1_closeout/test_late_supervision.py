from copy import deepcopy
import numpy as np
import pytest
import torch
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.late_supervision import training,config,data
from research.p1_closeout.runtime import Paused,Budget

def fixture(tmp_path):
    seed=6101;path=tmp_path/'original';base.seed_all(seed,torch)
    head=bridge.build_head(5,{'head':{'hidden':16}});opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.01)
    loss=head(torch.ones(4,5)).square().mean();loss.backward();opt.step()
    pointer=base.save_checkpoint(path,head,opt,1,np.random.default_rng(seed),'source',Budget(path,1))
    cfg={'digest':'n15-cpu-fixture','feature_dim':5,'head':{'hidden':16},'caps_hours':{'train_each':1},'dense_cache':'fixture',
        'initial':{str(seed):{'run':str(path),'step':1,'sha256':pointer['sha256']}},
        'train':{'updates':8,'batch':4,'candidate_late_contexts':12,'late_rng_offset':100000,'checkpoint_every':4,'lr':.0003,'weight_decay':.01,'beta':.02}}
    rng=np.random.default_rng(18)
    dense={'z':rng.normal(size=(12,6,5)).astype('float32'),'labels':rng.normal(size=(12,6,6,2)).astype('float32')}
    late={'z':rng.normal(size=(7,5)).astype('float32'),'labels':rng.normal(size=(7,6,2)).astype('float32'),'reset_seeds':np.array([7,7,8,8,8,8,8])}
    return cfg,dense,late

def test_matched_clone_and_numerically_exact_resume(tmp_path):
    cfg,dense,late=fixture(tmp_path)
    with pytest.raises(Paused):training.train(cfg,tmp_path/'resumed',6101,'candidate',device='cpu',pool=dense,late_pool=late,pause_after=4)
    spent=common.read_json(tmp_path/'resumed/budget_ledger.json')['spent_seconds']
    training.train(cfg,tmp_path/'resumed',6101,'candidate',device='cpu',pool=dense,late_pool=late)
    training.train(cfg,tmp_path/'full',6101,'candidate',device='cpu',pool=dense,late_pool=late)
    training.train(cfg,tmp_path/'control',6101,'control',device='cpu',pool=dense,late_pool=late)
    a,_=base.load_checkpoint(tmp_path/'resumed');b,_=base.load_checkpoint(tmp_path/'full');c,_=base.load_checkpoint(tmp_path/'control')
    assert training.state_digest(a['head'])==training.state_digest(b['head'])
    assert training.state_digest(a['optimizer'])==training.state_digest(b['optimizer'])
    assert a['sampler_rng']==b['sampler_rng']==c['sampler_rng']
    assert common.read_json(tmp_path/'resumed/INITIALIZATION.json')==common.read_json(tmp_path/'control/INITIALIZATION.json')
    assert common.read_json(tmp_path/'resumed/budget_ledger.json')['spent_seconds']>=spent

def test_equal_episode_sampling_does_not_favor_longer_teacher_episode():
    seeds=np.array([7]+[8]*19);indices=training.late_indices(seeds,np.random.default_rng(9),10000)
    fraction=(seeds[indices]==7).mean()
    assert .47<fraction<.53

def test_data_qualification_requires_success_and_complete_executed_targets():
    cfg={'selection':[1,2],'minimum_eligible_labels':20}
    rows=[{'valid':True,'success':True,'queries':[{'eligible':True}]*10} for _ in range(2)]
    assert data.qualify(cfg,rows)
    rows[0]['queries'][0]={'eligible':False};assert not data.qualify(cfg,rows)
    rows[0]['queries'][0]={'eligible':True};rows[1]['success']=False;assert not data.qualify(cfg,rows)

def test_signal_requires_both_seed_intervals_and_qualified_control():
    cfg={'models':['control_6101','candidate_6101','control_6102','candidate_6102'],'seeds':[6101,6102],'gate':{'minimum_control_successes':4},
        'reading_rules':{s:s for s in ('baseline_unqualified','development_late_supervision_signal','no_late_supervision_signal')}}
    summary={m:{'count':20,'successes':8,'invalid':0} for m in cfg['models']};effects={str(s):{'paired_bootstrap_95_percent_interval_pp':[5,30]} for s in cfg['seeds']}
    assert config.decide(cfg,summary,effects)['reading']=='development_late_supervision_signal'
    effects['6102']['paired_bootstrap_95_percent_interval_pp'][0]=0
    assert config.decide(cfg,summary,effects)['reading']=='no_late_supervision_signal'
    summary['control_6102']['successes']=3
    assert config.decide(cfg,summary,effects)['reading']=='baseline_unqualified'
    summary['candidate_6101']['invalid']=1
    with pytest.raises(ValueError):config.decide(cfg,summary,effects)

def test_complete_checkpoint_fallback_retains_previous_verified_update(tmp_path):
    cfg,dense,late=fixture(tmp_path)
    training.train(cfg,tmp_path/'train',6101,'candidate',device='cpu',pool=dense,late_pool=late)
    pointer=common.read_json(tmp_path/'train/CHECKPOINT.json');(tmp_path/'train'/pointer['current']['file']).write_bytes(b'broken')
    state,item=base.load_checkpoint(tmp_path/'train')
    assert item==pointer['previous'] and state['step']==4

def test_collector_raw_slice_keeps_real_inputs_and_attempt_receipts(tmp_path):
    from types import SimpleNamespace
    raw=np.arange(32,dtype=np.float32).reshape(16,2)/1000
    def chunk(window,seed):window[0]['cam_top'][:]=0;return raw
    teacher=SimpleNamespace(server=SimpleNamespace(torch=torch,chunk=chunk))
    cfg={'prefix_steps':6,'max_teacher_calls':3,'camera_health':{'min_std_uint8':1.,'max_zero_fraction':.99}}
    collector=data.Collector(cfg,tmp_path,teacher,{'action_xy':np.ones((6,2))},7)
    image=np.arange(768,dtype=np.uint8).reshape(16,16,3)
    window=[{'cam_top':image.copy(),'cam_side':image.copy(),**{k:1. for k in common.STATE_NAMES}} for _ in range(2)]
    assert np.array_equal(collector.chunk(window),np.ones((6,2)))
    assert not (tmp_path/'teacher_query_ledger.json').exists()
    assert np.array_equal(collector.chunk(window),raw[1:7])
    assert np.array_equal(window[0]['cam_top'],image)
    q=collector.queries[0]
    with np.load(tmp_path/q['file']) as saved:
        assert np.array_equal(saved['label'],saved['teacher_raw_chunk'][1:7])
        assert saved['cam_top'].shape==(2,16,16,3) and saved['joint_state'].shape==(2,5)
    assert common.read_json(tmp_path/'teacher_query_ledger.json')['attempted_calls']==1

def test_unqualified_collection_does_not_dispatch_training(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from research.late_supervision import control
    cfg={'digest':'data-gate-fixture','models':[],'train':{'updates':1}}
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'READY','contract_digest':cfg['digest'],'stages':{}})
    @contextmanager
    def owner(*args,**kwargs):yield
    monkeypatch.setattr(common,'worker_session',owner);monkeypatch.setattr(config,'validate',lambda _:None)
    monkeypatch.setattr(control,'wait_for_lab',lambda _:None)
    def collect(cfg,path):
        receipt={'status':'COMPLETE','contract_digest':cfg['digest'],'qualified':False}
        common.write_json(path/'RESULT.json',receipt);return receipt
    monkeypatch.setattr(data,'collect',collect)
    monkeypatch.setattr(data,'features',lambda *_:pytest.fail('unqualified data must not trigger feature or training work'))
    control.worker(cfg,tmp_path,'isolated fixture')
    assert common.read_json(tmp_path/'PIPELINE_STATE.json')['status']=='DATA_UNQUALIFIED'
    assert common.read_json(tmp_path/'RESULT.json')['training_updates']==0
