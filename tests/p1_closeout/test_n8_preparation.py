from copy import deepcopy
from pathlib import Path
import importlib.util
import numpy as np
import pytest
import torch
from research.baseline_stability import training,config,compute,control
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused

def recipe():
    return {'digest':'fixture','head':{'hidden':16},'train':{'updates':8,'batch':4,'lr':.0003,'weight_decay':.01,'beta':.02,'checkpoint_every':4},
            'caps_hours':{'train_each':1,'evaluation':1},'dense_cache':'unused'}

def data():
    rng=np.random.default_rng(918)
    return {'z':rng.normal(size=(12,6,5)).astype('float32'),'labels':rng.normal(size=(12,6,6,2)).astype('float32')}

def test_seeded_construction_and_sampling_repeat(tmp_path):
    cfg=recipe();pool=data()
    for name in ('a','b'): training.train(cfg,tmp_path/name,6101,lambda **_:None,device='cpu',pool=pool)
    a,_=training.load_checkpoint(tmp_path/'a');b,_=training.load_checkpoint(tmp_path/'b')
    assert all(torch.equal(a['head'][k],b['head'][k]) for k in a['head'])
    assert a['sampler_rng']==b['sampler_rng']

def test_pause_resume_matches_uninterrupted_updates(tmp_path):
    cfg=recipe();pool=data(); run=tmp_path/'paused'
    def pause(**details):
        if details['updates']==4: raise Paused('fixture safe update boundary')
    with pytest.raises(Paused): training.train(cfg,run,6102,pause,device='cpu',pool=pool)
    partial,_=training.load_checkpoint(run); assert partial['step']==4
    ledger=common.read_json(run/'budget_ledger.json')['spent_seconds']
    training.train(cfg,run,6102,lambda **_:None,device='cpu',pool=pool)
    training.train(cfg,tmp_path/'continuous',6102,lambda **_:None,device='cpu',pool=pool)
    resumed,_=training.load_checkpoint(run);full,_=training.load_checkpoint(tmp_path/'continuous')
    assert all(torch.equal(resumed['head'][k],full['head'][k]) for k in full['head'])
    assert common.read_json(run/'budget_ledger.json')['spent_seconds']>=ledger

def test_corrupt_current_uses_previous_complete_checkpoint(tmp_path):
    training.train(recipe(),tmp_path,6101,lambda **_:None,device='cpu',pool=data())
    pointer=common.read_json(tmp_path/'CHECKPOINT.json');(tmp_path/pointer['current']['file']).write_bytes(b'broken')
    saved,item=training.load_checkpoint(tmp_path)
    assert item['step']==saved['step']==4

def test_identity_mismatch_refuses_restore(tmp_path):
    cfg=recipe();training.train(cfg,tmp_path,6101,lambda **_:None,device='cpu',pool=data())
    cfg['digest']='different'
    with pytest.raises(ValueError,match='identity drift'): training.train(cfg,tmp_path,6101,lambda **_:None,device='cpu',pool=data())

def test_decision_checks_complete_matrix_and_floor():
    cfg={'seeds':[6101,6102],'models':['seeded_6101','seeded_6102','old_6101','old_6102'],'pools':{'x':{}},'reading_rules':{'baseline_calibrated':'yes','baseline_not_calibrated':'no'}}
    summary={f'{m}|x':{'count':10,'successes':2,'invalid':0} for m in cfg['models']}
    assert config.decide(cfg,summary)['reading']=='baseline_calibrated'
    summary['seeded_6102|x']['successes']=0
    assert config.decide(cfg,summary)['reading']=='baseline_not_calibrated'
    summary.pop('old_6102|x')
    with pytest.raises(ValueError,match='incomplete'): config.decide(cfg,summary)

def test_evaluation_commits_provenance_and_resume_skips_all(tmp_path,monkeypatch):
    cfg=recipe(); cfg.update(scope='CPU engineering fixture',models=['old_6101','old_6102','seeded_6101','seeded_6102'],seeds=[6101,6102],episodes=40,max_steps=6,
        pools={'x':{'resets':[{'seed':s,'initial_state_sha256':str(s)} for s in range(10)]}},
        reading_rules={'baseline_calibrated':'yes','baseline_not_calibrated':'no'})
    class Backend:
        def __init__(self,device):self.closed=False
        def close(self):self.closed=True
    calls=[]
    def trajectory(*args,**kwargs):
        calls.append(kwargs['reset_seed']);chunk=np.ones((6,2),dtype='float32')
        kwargs['on_replan']({'step':0,'chunk':chunk})
        return {'valid':True,'success':True}, {'action_xy':chunk}
    monkeypatch.setattr(compute.rollout,'trajectory',trajectory)
    class Server:
        def close(self):pass
    first=compute.evaluate(cfg,tmp_path,lambda **_:None,device='cpu',backend_factory=Backend,server_factory=lambda m:Server())
    assert first['episodes']==40 and len(calls)==40
    def fail_factory(name):raise AssertionError('completed units must not load a model')
    second=compute.evaluate(cfg,tmp_path,lambda **_:None,device='cpu',backend_factory=Backend,server_factory=fail_factory)
    assert first['summary']==second['summary'] and len(calls)==40

def test_resume_never_creates_formal_run(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'RUN',tmp_path/'no_run');monkeypatch.setattr(config,'load',lambda:recipe());monkeypatch.setattr(config,'validate',lambda _:None)
    with pytest.raises(ValueError,match='cannot create'):control.main(['resume','--user-note','fixture'])
    assert not config.RUN.exists()

def test_p2_overlay_only_reclassifies_verified_training_progress(tmp_path):
    path=common.ROOT/'extensions/manipulation_lab/p2_recovery_adapter.py'
    spec=importlib.util.spec_from_file_location('p2_overlay_test',path);adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    head=tmp_path/'head'; evaluation=tmp_path/'eval'; report={'updates_run':1000,'updates_requested':1000,'elapsed_seconds':135.7}
    raw=lambda p:{'status':'RUNNING','done':0}
    assert adapter.verified_progress(head,raw,head,report)['status']=='COMPLETE'
    assert adapter.verified_progress(evaluation,raw,head,report)==raw(evaluation)

def test_serving_uses_checkpoint_and_exact_action_unnormalization(tmp_path,monkeypatch):
    cfg=recipe();training.train(cfg,tmp_path/'trained',6101,lambda **_:None,device='cpu',pool=data())
    stats=tmp_path/'stats.json';common.write_json(stats,{'action':{'min':[-.2,-.3],'max':[.4,.5]}})
    cfg.update(feature_dim=5,action_stats=str(stats))
    class Conditioning:
        def __init__(self,*args,**kwargs):pass
        def load(self):pass
        def conditioning(self,window):return np.arange(5,dtype='float32')
        def close(self):pass
    monkeypatch.setattr(compute.bridge,'TeacherConditioningServer',Conditioning)
    server=compute.SeededServer(cfg,tmp_path/'trained','cpu')
    with torch.inference_mode(): normalized=server.head(torch.arange(5,dtype=torch.float32)[None])[0].numpy()
    expected=server.stats.unnormalize(normalized).astype('float32')
    assert np.array_equal(server.chunk([{},{}]),expected)

def test_duplicate_launch_reservation_is_refused(tmp_path):
    from research.g2_diagnostic import control as original
    original.start(recipe(),tmp_path/'run','launch','CPU fixture')
    with pytest.raises((ValueError,FileExistsError)):original.start(recipe(),tmp_path/'run','launch','duplicate')

def test_nonfinite_training_does_not_commit_an_endpoint(tmp_path):
    pool=data();pool['labels'][:]=np.nan
    with pytest.raises(ValueError,match='nonfinite'):training.train(recipe(),tmp_path,6101,lambda **_:None,device='cpu',pool=pool)
    assert not (tmp_path/'RESULT.json').exists()
