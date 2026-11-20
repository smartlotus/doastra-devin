from copy import deepcopy
import numpy as np
import pytest
import torch
from research.matched_execution_loss import training,config
from research.baseline_stability import training as retained
from research.skill_recovery import teacher_feature_bridge as bridge,common
from research.p1_closeout.runtime import Paused

def cfg():
    return {'digest':'engineering-fixture','feature_dim':5,'head':{'hidden':16},'dense_cache':'unused',
        'train':{'updates':8,'batch':4,'lr':.0003,'weight_decay':.01,'beta':.02,'checkpoint_every':4,'decay':.01,'execution_lambda':1.},
        'caps_hours':{'train_each':1.}}

def pool():
    rng=np.random.default_rng(918);return {'z':rng.normal(size=(12,6,5)).astype('float32'),'labels':rng.normal(size=(12,6,6,2)).astype('float32')}

def test_initialization_matches_retained_seeded_construction():
    c=cfg();retained.seed_all(6101,torch);reference=bridge.build_head(5,{'head':c['head']})
    candidate,digest=training.build_matched_head(c,6101,'cpu')
    assert digest==training.parameter_digest(reference)
    assert all(torch.equal(candidate.state_dict()[key],value) for key,value in reference.state_dict().items())

def test_candidate_pause_resume_matches_uninterrupted_updates(tmp_path):
    c=cfg();data=pool()
    def pause(**details):
        if details['updates']==4:raise Paused('fixture safe update')
    with pytest.raises(Paused):training.train(c,tmp_path/'paused',6102,pause,device='cpu',pool=data)
    spent=common.read_json(tmp_path/'paused/budget_ledger.json')['spent_seconds']
    training.train(c,tmp_path/'paused',6102,lambda **_:None,device='cpu',pool=data)
    training.train(c,tmp_path/'full',6102,lambda **_:None,device='cpu',pool=data)
    a,_=retained.load_checkpoint(tmp_path/'paused');b,_=retained.load_checkpoint(tmp_path/'full')
    assert all(torch.equal(a['head'][key],b['head'][key]) for key in b['head'])
    assert a['sampler_rng']==b['sampler_rng']
    assert common.read_json(tmp_path/'paused/budget_ledger.json')['spent_seconds']>=spent

def test_same_initialization_and_sampler_objective_is_the_difference(tmp_path):
    c=cfg();data=pool();c['train']['execution_lambda']=0.
    training.train(c,tmp_path/'candidate_as_control',6101,lambda **_:None,device='cpu',pool=data)
    retained.train(c,tmp_path/'reference',6101,lambda **_:None,device='cpu',pool=data)
    a,_=retained.load_checkpoint(tmp_path/'candidate_as_control');b,_=retained.load_checkpoint(tmp_path/'reference')
    assert all(torch.equal(a['head'][key],b['head'][key]) for key in b['head'])
    assert a['sampler_rng']==b['sampler_rng']

def test_decision_requires_both_seeds_and_valid_controls():
    c={'models':['control_6101','candidate_6101','control_6102','candidate_6102'],'seeds':[6101,6102],
       'gate':{'minimum_control_successes':4},'reading_rules':{s:s for s in ('baseline_unqualified','development_recipe_signal','no_matched_loss_signal')}}
    summary={f'{m}|F4':{'count':20,'successes':5,'invalid':0,'camera_health_all_valid':True} for m in c['models']}
    contrast={str(s):{'paired_bootstrap_95_percent_interval_pp':[5,30]} for s in c['seeds']}
    assert config.decide(c,summary,contrast)['reading']=='development_recipe_signal'
    contrast['6102']['paired_bootstrap_95_percent_interval_pp'][0]=0
    assert config.decide(c,summary,contrast)['reading']=='no_matched_loss_signal'
    summary['control_6101|F4']['successes']=3
    assert config.decide(c,summary,contrast)['reading']=='baseline_unqualified'
    summary['candidate_6101|F4']['camera_health_all_valid']=False
    with pytest.raises(ValueError):config.decide(c,summary,contrast)

def test_qualified_episode_matrix_resumes_without_new_model_calls(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from research.matched_execution_loss import evaluate
    c=cfg();c.update(models=['control_6101','candidate_6101','control_6102','candidate_6102'],seeds=[6101,6102],episodes=80,max_steps=6,new_training_updates=16,
        scope='CPU-only engineering fixture',camera_health={'min_std_uint8':1.,'max_zero_fraction':.99},
        pools={'F4':{'resets':[{'seed':s,'initial_state_sha256':str(s)} for s in range(20)]}},
        gate={'minimum_control_successes':4,'bootstrap_seed':7301},reading_rules={s:s for s in ('baseline_unqualified','development_recipe_signal','no_matched_loss_signal')})
    c['caps_hours']['evaluation']=1
    class Backend:
        def __init__(self,*args):pass
        def close(self):pass
    class Inner:
        def __init__(self):self.teacher=SimpleNamespace(_server=SimpleNamespace(backend=Backend()))
        def chunk(self,window):return np.ones((6,2),dtype='float32')
        def synchronize(self):pass
    calls=[]
    def trajectory(guard,server,**kw):
        calls.append(kw['reset_seed']);image=np.arange(768,dtype='uint8').reshape(16,16,3)
        chunk=server.chunk([{'cam_top':image,'cam_side':image} for _ in range(2)])
        kw['on_replan']({'step':0,'chunk':chunk})
        return {'valid':True,'success':True,'reset_seed':kw['reset_seed'],'steps':6,'generations':1,'wall_s':.1,'stage':'complete','reached_near':True,'closed_angle':True},{'action_xy':chunk}
    monkeypatch.setattr(evaluate.rollout,'trajectory',trajectory)
    monkeypatch.setattr(evaluate,'bound_release',lambda backend:backend.close())
    first=evaluate.execute(c,tmp_path/'evaluation',backend_factory=Backend,server_factory=lambda _:Inner())
    assert first['episodes']==80 and first['training_updates']==16 and len(calls)==80
    def refuse(name):raise AssertionError('committed cells must not load a model')
    second=evaluate.execute(c,tmp_path/'evaluation',backend_factory=Backend,server_factory=refuse)
    assert first['summary']==second['summary'] and len(calls)==80
