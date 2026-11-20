from copy import deepcopy
import hashlib
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,runner


def main():
    cfg=config.base()
    old=common.read_json(config.ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')
    cfg.update(resets=old['resets'][:2],episodes=8,max_steps=6,engineering_only=True,max_forward_attempts=16,replay_allowance=8)
    cfg['digest']=config.digest(cfg);root=config.ROOT/'.runtime/g1_noise_native_v2_20261013'
    if (root/'continuous/RESULT.json').exists():raise ValueError('completed native proof retained')
    with common.worker_session(root/'continuous',stage='G1 readout native continuous',device='cuda'):
        runner.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='G1 readout native STOP',device='cuda'):
            runner.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('native STOP ignored')
    retained={str(p):common.sha256_file(p) for p in (root/'paused/units').rglob('*') if p.is_file()}
    cycle_control.resume(root/'paused',note='Publication Goal authorizes exact isolated native resume')
    with common.worker_session(root/'paused',stage='G1 readout native resume',device='cuda'):
        runner.execute(cfg,root/'paused')
    for p,h in retained.items():
        if common.sha256_file(p)!=h:raise ValueError('committed unit overwritten')
    stats=common.read_json(cfg['action_stats']);minimum=np.asarray(stats['action']['min'],dtype=np.float32)
    span=np.asarray(stats['action']['max'],dtype=np.float32)-minimum
    for base in (root/'continuous',root/'paused'):
        assert common.read_json(base/'CALLS.json')['attempted']==8
        for name in cfg['models']:
            for reset in cfg['resets']:
                row,a=common.episode_unit(base,'evaluation',name+'|home|'+str(reset['seed']))
                assert row['policy_generations']==1 and row['initial_state_sha256']==reset['initial_state_sha256']
                raw=a['mixture_sampled'] if name.startswith('sample_') else a['mixture_center']
                assert np.array_equal(raw.reshape(-1,6,2),a['mixture_normalized'])
                assert np.array_equal(a['mixture_center']+a['mixture_noise'],a['mixture_sampled'])
                assert np.array_equal((a['mixture_normalized']+1)/2*span+minimum,a['mixture_out'])
    from .audit import audit
    for base in (root/'continuous',root/'paused'):
        common.write_json(base/'NATIVE_RAW_AUDIT.json',audit(cfg,base))
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),
        'run':str(root),'continuous_units':8,'resumed_units':8,'resumed_attempted_calls':8,
        'preserved_unit_files':len(retained),'new_pool_policy_unopened':True,
        'scope':'both heads/readouts;NVIDIA CUDA/OpenGL;independent saved-forward audit;action provenance;committed episode STOP/resume;not live pixelwise equivalence'})
    print('G1 native PASS:8 continuous units,1+7 resumed;all committed bytes preserved.')
