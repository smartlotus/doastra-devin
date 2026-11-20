from copy import deepcopy
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,evaluation


def main():
    cfg=config.build();cfg=deepcopy(cfg)
    cfg.update(models=['gated_6101'],states=[dict(s,continuation_steps=6) for s in cfg['states'][:2]],episodes=2,engineering_only=True)
    # Engineering identity remains separate from science; no gate outcome is read here.
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    root=config.ROOT/'.runtime/local_policy_edit_native_20261012_v2'
    if (root/'continuous/RESULT.json').exists():raise ValueError('native proof retained;do not overwrite')
    with common.worker_session(root/'continuous',stage='native continuous2 banked units',device='cuda'):
        evaluation.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='native pause after1 committed unit',device='cuda'):
            evaluation.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('native STOP not observed')
    if len(list((root/'paused/units/evaluation').glob('*.json')))!=1:raise ValueError('pause did not retain exactly one committed unit')
    cycle_control.resume(root/'paused',note='Publication Goal native exact-unit resume')
    with common.worker_session(root/'paused',stage='native resume skips committed unit',device='cuda'):
        evaluation.execute(cfg,root/'paused')
    for state in cfg['states']:
        key='gated_6101|'+state['id'];a=common.episode_unit(root/'continuous','evaluation',key)[1];b=common.episode_unit(root/'paused','evaluation',key)[1]
        if set(a)!=set(b) or any(not np.array_equal(a[k],b[k]) for k in a):raise ValueError('native resumed banked short trajectory differs')
    calls=common.read_json(root/'paused/CALLS.json')['attempted']
    if calls!=2:raise ValueError('committed unit recomputed/counter duplicated')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),
        'continuous_units':2,'pause_committed_units':1,'resumed_units':2,'resumed_calls':calls,
        'short_banked_first_window_trajectories_exact':True,'scope':'two6-action continuations from admitted real physical banks;not universal live-pixel determinism',
        'teacher_action_queries':0,'optimizer_updates':0,'formal_efficacy_started':False})
    print('Local edit native PASS: exact2-unit continuous versus1+resume,zero repeated committed call.')


if __name__=='__main__':main()
