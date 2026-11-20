from copy import deepcopy
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from research.action_effect.rehearsal import state_equal
from research.action_effect import model
from research.baseline_stability.training import load_checkpoint
from . import config,train


def main():
    cfg=deepcopy(config.build());root=config.ROOT/'.runtime/paired_effect_native_20261013'
    if (root/'differential/paused/RESULT.json').exists():raise ValueError('completed native evidence retained')
    cfg.update(updates=8,max_attempted_updates=12)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'});checks={}
    for arm in cfg['arms']:
        base=root/arm
        with common.worker_session(base/'continuous',stage='paired-effect native continuous',device='cuda'):train.train(cfg,base/'continuous',arm)
        try:
            with common.worker_session(base/'paused',stage='paired-effect native STOP',device='cuda'):train.train(cfg,base/'paused',arm,request_stop_after=4)
        except Paused:pass
        else:raise ValueError('STOP ignored')
        assert common.read_json(base/'paused/CHECKPOINT.json')['current']['step']==4
        cycle_control.resume(base/'paused',note='Active Goal authorizes native exact resume')
        with common.worker_session(base/'paused',stage='paired-effect native resume',device='cuda'):train.train(cfg,base/'paused',arm)
        a,_=load_checkpoint(base/'continuous');b,_=load_checkpoint(base/'paused')
        fields=('head','optimizer','sampler_rng','python_rng','numpy_rng','torch_rng','cuda_rng','step','identity')
        checks[arm]={k:state_equal(a[k],b[k]) for k in fields}
        assert all(checks[arm].values()) and a['step']==8
        assert common.read_json(base/'paused/UPDATE_ATTEMPTS.json')['attempted']==8
    a,_=load_checkpoint(root/'pointwise/continuous');b,_=load_checkpoint(root/'differential/continuous')
    assert state_equal(a['sampler_rng'],b['sampler_rng'])
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'checks':checks,
        'gpu':model.require_gpu(),'native_run':str(root),'scope':'two losses,CUDA continuous8 equals4+resume4;equal sampler state;validation outcomes unused'})


if __name__=='__main__':main()
