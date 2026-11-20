from copy import deepcopy
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,runner


def main():
    cfg=deepcopy(config.build());old=common.read_json(config.ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')
    cfg.update(models=['sequence_6101'],resets=old['resets'][:2],episodes=2,max_steps=6,engineering_only=True)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    root=config.ROOT/'.runtime/temporal_policy_edit_native_20261013'
    if (root/'continuous/RESULT.json').exists():raise ValueError('completed native evidence retained')
    with common.worker_session(root/'continuous',stage='temporal native continuous',device='cuda'):runner.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='temporal native STOP',device='cuda'):runner.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('nativeSTOP not honored')
    cycle_control.resume(root/'paused',note='Active Goal authorizes exact native resume')
    with common.worker_session(root/'paused',stage='temporal native resume',device='cuda'):runner.execute(cfg,root/'paused')
    for reset in cfg['resets']:
        for path in (root/'continuous',root/'paused'):
            row,a=common.episode_unit(path,'evaluation',f'sequence_6101|home|{reset["seed"]}')
            if row['initial_state_sha256']!=reset['initial_state_sha256'] or row['policy_generations']!=1:raise ValueError('native identity/call accounting')
    if common.read_json(root/'paused/CALLS.json')['attempted']!=2:raise ValueError('committed native unit repeated')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'old_P1_reset_ids':[r['seed'] for r in cfg['resets']],
       'continuous_calls':2,'paused_then_resumed_calls':2,'safe_unit':'committed episode;unfinished episode recomputes and charges calls',
       'scope':'real serving/physical pairing/STOP-resume;no bitwise live RGB promise;CPU tests cover temporal state transitions'})
