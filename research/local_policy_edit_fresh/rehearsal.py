from copy import deepcopy
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,runner


def main():
    cfg=deepcopy(config.build());old=common.read_json(config.ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')
    # Rehearse on two already-used P1 states;the new20 remain policy-unopened.
    cfg.update(models=['hardself_6101'],resets=old['resets'][:2],episodes=2,max_steps=6,engineering_only=True)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    root=config.ROOT/'.runtime/local_policy_edit_fresh_native_20261013'
    if (root/'continuous/RESULT.json').exists():raise ValueError('completed native proof retained')
    with common.worker_session(root/'continuous',stage='warm frozen server two-reset qualification',device='cuda'):runner.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='fresh native pause after committed unit',device='cuda'):runner.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('nativeSTOP not observed')
    cycle_control.resume(root/'paused',note='Goal authorized exact native episode resume')
    with common.worker_session(root/'paused',stage='fresh native exact remaining unit',device='cuda'):runner.execute(cfg,root/'paused')
    # First reset RGB may vary by renderer lifetime;qualify physics and action provenance,
    # plus identical head/patch outputs on archived conditioning independently.
    for r in cfg['resets']:
        key='hardself_6101|home|'+str(r['seed'])
        for p in (root/'continuous',root/'paused'):
            row,a=common.episode_unit(p,'evaluation',key)
            if row['initial_state_sha256']!=r['initial_state_sha256'] or row['policy_generations']!=1:raise ValueError('native actual reset/call semantics')
    if common.read_json(root/'paused/CALLS.json')['attempted']!=2:raise ValueError('native committed forward repeated')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'old_P1_reset_ids':[r['seed'] for r in cfg['resets']],
        'new20_policy_outputs_inspected':False,'continuous_two_units':2,'paused_one_then_resumed_units':2,'resumed_calls':2,
        'scope':'actual full-reset interface,warm-model lifecycle,committed-unit skip and raw action accounting;not bitwise live-render equivalence','teacher_queries':0,'optimizer_updates':0})
    print('Fresh native PASS:new20 policy-unopened,old-state warm-server/episode-resume qualified.')
