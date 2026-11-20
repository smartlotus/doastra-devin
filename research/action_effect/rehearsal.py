from copy import deepcopy
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,train,model
from research.baseline_stability.training import load_checkpoint


def state_equal(a,b):
    import torch,numpy as np
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    cfg=deepcopy(config.build());root=config.ROOT/'.runtime/action_effect_native_20261013_v5'
    if (root/'paused/RESULT.json').exists():raise ValueError('completed native proof retained')
    cfg.update(updates=8,max_attempted_updates=12,replay_allowance=4)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    with common.worker_session(root/'continuous',stage='action-effect native CUDA continuous',device='cuda'):train.train(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='action-effect native CUDA STOP',device='cuda'):train.train(cfg,root/'paused',request_stop_after=4)
    except Paused:pass
    else:raise ValueError('native STOP not honored')
    before=common.read_json(root/'paused/CHECKPOINT.json')
    cycle_control.resume(root/'paused',note='Active Goal authorizes exact action-effect native resume')
    with common.worker_session(root/'paused',stage='action-effect native CUDA exact resume',device='cuda'):train.train(cfg,root/'paused')
    after=common.read_json(root/'paused/CHECKPOINT.json')
    if after['current']['step']!=8 or before['current']['step']!=4:raise ValueError('native resume accounting')
    continuous,_=load_checkpoint(root/'continuous');resumed,_=load_checkpoint(root/'paused')
    fields=('head','optimizer','sampler_rng','python_rng','numpy_rng','torch_rng','cuda_rng','step','identity')
    checks={k:state_equal(continuous[k],resumed[k]) for k in fields}
    if not all(checks.values()):raise ValueError('native scientific state differs:'+str(checks))
    attempts={p:common.read_json(root/p/'UPDATE_ATTEMPTS.json')['attempted'] for p in ('continuous','paused')}
    if set(attempts.values())!={8}:raise ValueError('native replay/counter changed')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'continuous_updates':8,'paused_updates':8,'stop_checkpoint_step':before['current']['step'],'resume_checkpoint_step':after['current']['step'],
        'bitwise_scientific_state_checks':checks,'attempted_updates':attempts,'native_run':str(root),'gpu':model.require_gpu(),
        'scope':'actual CUDA:0 training;continuous8 equals4+resume4 in model/optimizer/sampler/all RNG;no validation/heldout predictor outcome used'})
