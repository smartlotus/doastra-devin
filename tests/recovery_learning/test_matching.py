from copy import deepcopy
import numpy as np
import pytest
import torch
from research.recovery_learning import training as new,config,features,runtime
from research.coupled_learning import training as prior
from research.late_supervision.training import state_digest
from research.skill_recovery import common

def rng():return new.FiveSamplers(6101,100000,200000,300000,400000)
def pools():
    z=torch.arange(12*6*3,dtype=torch.float32).reshape(12,6,3)
    y=torch.arange(12*6*6*2,dtype=torch.float32).reshape(12,6,6,2)
    def pool(n,offset):return {'z':torch.arange(n*3,dtype=torch.float32).reshape(n,3)+offset,'labels':torch.arange(n*12,dtype=torch.float32).reshape(n,6,2)+offset,'masks':torch.ones(n,6,2),'reset_seeds':np.repeat([1,2],[n//2,n-n//2])}
    return z,y,pool(16,100),pool(24,200),pool(12,300),pool(53,400)

def test_control_is_original_n30_candidate_and_only24_slots_change():
    z,y,old,angular,coupled,recovery=pools();cfg={'feature_dim':3,'train':{'batch':64}}
    control_rng=rng();candidate_rng=rng();reference=prior.FourSamplers(6101,100000,200000,300000)
    for _ in range(3):
        control=new.compose(z,y,old,angular,coupled,recovery,control_rng,cfg,'control')
        candidate=new.compose(z,y,old,angular,coupled,recovery,candidate_rng,cfg,'candidate')
        original=prior.compose(z,y,old,angular,coupled,reference,cfg,'candidate')
        for c,o,a in zip(control,original,candidate):assert torch.equal(c,o) and torch.equal(c[:360],a[:360])
        assert state_digest(control_rng.state)==state_digest(candidate_rng.state)
        assert state_digest({k:control_rng.state[k] for k in reference.state})==state_digest(reference.state)

def test_recovery_is_exactly_balanced_and_restores_stream():
    seeds=np.repeat([14,5],[45,8]);r=rng();snap=deepcopy(r.state)
    values=new.recovery_indices(seeds,r.recovery)
    assert np.sum(seeds[values]==14)==12 and np.sum(seeds[values]==5)==12
    r.state=snap;assert np.array_equal(values,new.recovery_indices(seeds,r.recovery))
    with pytest.raises(ValueError):r.state={k:v for k,v in snap.items() if k!='recovery'}

def test_terminal_padding_refused():
    labels=np.zeros((2,6,2));masks=np.ones_like(labels);masks[0,4:]=0;masks[1,3:]=0
    features.validate_masks(labels,masks,[4,3]);masks[0,5]=1
    with pytest.raises(ValueError):features.validate_masks(labels,masks,[4,3])

def matrix():
    c={'states':[{'id':'a'},{'id':'b'},{'id':'retention_coupled'}],'models':['control_6101','candidate_6101','candidate_6102','control_6102'],'seeds':[6101,6102],
        'reading_rules':{'recovery_local_learning_signal':'pass','recovery_local_gain_not_established':'stop'}}
    rows=[{'state_id':s['id'],'model':m,'success':m.startswith('candidate'),'valid':True,'camera_health_all_valid':True} for s in c['states'] for m in c['models']]
    return c,rows

def test_strict_signal_and_retention_loss_and_incomplete_refusal():
    c,rows=matrix();assert config.decide(c,rows)['reading']=='recovery_local_learning_signal'
    rows[-1]['success']=True;rows[-2]['success']=False
    assert config.decide(c,rows)['reading']=='recovery_local_gain_not_established'
    with pytest.raises(ValueError):config.decide(c,rows[:-1])

def test_cumulative_cap_and_scoped_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime.time,'perf_counter',lambda:10.)
    run=tmp_path/'unit';b=runtime.Budget(run,1/3600);b.last=8.
    with pytest.raises(runtime.Paused):b.tick()
    assert (run/'BUDGET_EXHAUSTED.json').exists()
    resumed=runtime.Budget(run,1/3600)
    with pytest.raises(runtime.Paused):resumed.tick()
    with pytest.raises(ValueError):runtime.Budget(run,2/3600)

def test_actual_source_and_banks_are_frozen_and_qualified():
    cfg=config.build();assert len(cfg['states'])==3 and cfg['training_updates']==800
    for s in cfg['states']:assert common.episode_unit(s['bank_run'],'bank',s['bank_key'])
    assert all(v['optimizer_steps']==3600 for v in cfg['initial'].values())
