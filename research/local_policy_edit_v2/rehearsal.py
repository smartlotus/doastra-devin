from copy import deepcopy
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,control


def main():
    cfg=deepcopy(config.build());cfg.update(models=['hardself_6101'],states=[dict(s,continuation_steps=6) for s in cfg['states'][:2]],episodes=2,engineering_only=True)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    root=config.ROOT/'.runtime/local_policy_edit_v2_native_20261012'
    if (root/'continuous/RESULT.json').exists():raise ValueError('qualified native units retained')
    with common.worker_session(root/'continuous',stage='follow-up native continuous2',device='cuda'):control.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='follow-up native pause1',device='cuda'):control.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('native STOP not observed')
    cycle_control.resume(root/'paused',note='Goal authorized exact native committed-unit resume')
    with common.worker_session(root/'paused',stage='follow-up native resume2',device='cuda'):control.execute(cfg,root/'paused')
    for state in cfg['states']:
        key='hardself_6101|'+state['id'];a=common.episode_unit(root/'continuous','evaluation',key)[1];b=common.episode_unit(root/'paused','evaluation',key)[1]
        if any(not np.array_equal(a[k],b[k]) for k in a):raise ValueError('native resumed arrays differ')
    if common.read_json(root/'paused/CALLS.json')['attempted']!=2:raise ValueError('native committed call repeated')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'short2-unit_bank_resume_exact':True,
        'scope':'two6-action banked engineering continuations;not all live-pixel determinism','optimizer_updates':0,'new_teacher_queries':0})
    print('Follow-up native PASS:hard arbitration and self support use exact banked resume.')
