from copy import deepcopy
import random
import numpy as np
import pytest
from research.skill_recovery import common
from research.coupled_learning import config,training,control
from research.angular_supervision.features import validate_masks
from research.late_supervision.training import state_digest

def test_terminal_four_unexecuted_lanes_are_not_supervised():
    labels=np.zeros((12,6,2),np.float32);mask=np.ones_like(labels);mask[-1,2:]=0
    validate_masks(labels,mask,[6]*11+[2])
    mask[-1,2]=1
    with pytest.raises(ValueError,match='unexecuted'):validate_masks(labels,mask,[6]*11+[2])

def test_four_sampler_checkpoint_restores_all_cursors():
    rng=training.FourSamplers(6101,100000,200000,300000)
    for stream in (rng.original,rng.late,rng.angular,rng.coupled):stream.integers(100,size=37)
    saved=deepcopy(rng.state);expected=[stream.integers(50,size=33) for stream in (rng.original,rng.late,rng.angular,rng.coupled)]
    other=training.FourSamplers(6101,100000,200000,300000);other.state=saved
    assert all(np.array_equal(x,s.integers(50,size=33)) for x,s in zip(expected,(other.original,other.late,other.angular,other.coupled)))
    with pytest.raises(ValueError,match='four-stream'):other.state={k:v for k,v in saved.items() if k!='angular'}

def test_source_three_streams_and_adamw_are_preserved():
    import torch
    head=torch.nn.Linear(2,1);opt=torch.optim.AdamW(head.parameters(),lr=.0003)
    head(torch.ones(2,2)).sum().backward();opt.step()
    source_opt=deepcopy(opt.state_dict())
    for v in source_opt['state'].values():v['step']=torch.tensor(3400.)
    rng=training.FourSamplers(6101,100000,200000,300000)
    for stream in (rng.original,rng.late,rng.angular):stream.integers(100,size=23)
    states={k:deepcopy(rng.state[k]) for k in ('original','late','angular')}
    source={'head':deepcopy(head.state_dict()),'optimizer':source_opt,'sampler_rng':states,
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':[]}
    restored=training.FourSamplers(6101,100000,200000,300000);coupled_before=state_digest(restored.coupled.bit_generator.state)
    training.initialize(source,head,opt,restored,torch)
    assert state_digest({k:restored.state[k] for k in states})==state_digest(states)
    assert state_digest(restored.coupled.bit_generator.state)==coupled_before and training.optimizer_steps(opt.state_dict())==3400
    source['sampler_rng'].pop('angular')
    with pytest.raises(ValueError,match='three-stream'):training.initialize(source,head,opt,restored,torch)

def test_only_registered_48_angular_contexts_are_replaced():
    import torch
    dim=2;z=torch.zeros(10,6,dim);y=torch.zeros(10,6,6,2)
    def pool(value,seeds):
        n=len(seeds);return {'z':torch.full((n,dim),float(value)),'labels':torch.zeros(n,6,2),'masks':torch.ones(n,6,2),'reset_seeds':np.asarray(seeds)}
    old=pool(1,[7]*13);angular=pool(2,[18]*50+[5]*54);coupled=pool(3,[18]*12)
    a=training.FourSamplers(6101,100000,200000,300000);b=training.FourSamplers(6101,100000,200000,300000)
    cfg={'feature_dim':dim,'train':{'batch':64}}
    ctrl,_,_=training.compose(z,y,old,angular,coupled,a,cfg,'control');cand,_,_=training.compose(z,y,old,angular,coupled,b,cfg,'candidate')
    assert [(ctrl[:,0]==v).sum().item() for v in range(4)]==[192,96,96,0]
    assert [(cand[:,0]==v).sum().item() for v in range(4)]==[192,96,48,48]
    assert torch.equal(ctrl[:-48],cand[:-48]) and state_digest(a.state)==state_digest(b.state)

def fixture():
    cfg={'states':[{'id':'coupled'},{'id':'angular_6101'}],'models':['control_6101','candidate_6101','candidate_6102','control_6102'],'seeds':[6101,6102],
        'reading_rules':{'coupled_local_learning_signal':'signal','coupled_local_gain_not_established':'closed'}}
    rows=[{'state_id':s['id'],'model':m,'valid':True,'camera_health_all_valid':True,'success':s['id']=='angular_6101' or m.startswith('candidate')} for s in cfg['states'] for m in cfg['models']]
    return cfg,rows

def test_complete_healthy_coupled_learning_gate_and_retention():
    c,r=fixture();assert config.decide(c,r)['reading']=='coupled_local_learning_signal'
    next(x for x in r if x['state_id']=='angular_6101' and x['model']=='candidate_6101')['success']=False
    assert config.decide(c,r)['reading']=='coupled_local_gain_not_established'
    with pytest.raises(ValueError,match='complete'):config.decide(c,r[:-1])
    c,r=fixture();r[0]['valid']=False
    with pytest.raises(ValueError,match='healthy'):config.decide(c,r)

def test_correct_state_histories_and_original_horizons():
    c=config.build();assert c['states'][0]['cut_step']==870 and c['states'][0]['continuation_steps']==130
    assert c['states'][1]['id']=='angular_6101' and c['states'][1]['cut_step']==600 and c['states'][1]['continuation_steps']==400
    assert c['states'][0]['source_run'].endswith('initial_block_20261012\\evaluation')
    assert c['seeds']==[6101,6102] and c['training_updates']==800

@pytest.mark.parametrize('status',['COMPLETE','PAUSED'])
def test_automatic_resume_respects_completed_run_and_manual_stop(tmp_path,monkeypatch,status):
    monkeypatch.setattr(config,'RUN',tmp_path)
    monkeypatch.setattr(control.shared,'status',lambda r:{'status':status,'owner_alive':False,'dispatch_alive':False,'launcher_alive':False})
    if status=='PAUSED':(tmp_path/'STOP').write_text('manual')
    with pytest.raises(ValueError):control.check_resume(False)
    if status=='PAUSED':assert (tmp_path/'STOP').exists()

def test_frozen_training_counts_cannot_change(tmp_path,monkeypatch):
    from research.p1_closeout.contract import digest
    monkeypatch.setattr(config,'sources',lambda:{})
    cfg={'sources':{},'inputs':{},'training_updates':800,'episodes':8};cfg['digest']=digest(cfg)
    config.validate(cfg);cfg['training_updates']=1000
    with pytest.raises(ValueError,match='contract drift'):config.validate(cfg)
