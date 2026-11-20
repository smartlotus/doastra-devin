from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused
from . import config,runner

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n24-native-engineering-only',models=['control_6101','candidate_6101'],seeds=[6101],episodes=2,max_steps=12)
    cfg['pool']={'low':20287007,'high':20287007,'count':1}
    run=config.ROOT/'.runtime/n24_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('native evidence already retained')
    with common.worker_session(run/'pool',stage='N24 old-state native pool',device='cuda'):runner.materialize(cfg,run/'pool')
    try:
        with common.worker_session(run/'evaluation',stage='N24 native full-reset serving',device='cuda'):runner.evaluate(cfg,run/'evaluation',stop_after=1)
    except Paused:pass
    else:raise ValueError('native committed boundary not reached')
    key='control_6101|20287007';unit=run/'evaluation/units/evaluation'/(hashlib.sha256(key.encode()).hexdigest()+'.npz')
    sha=common.sha256_file(unit)
    try:
        with common.worker_session(run/'evaluation',stage='N24 native serving re-entry',device='cuda'):runner.evaluate(cfg,run/'evaluation',stop_after=2)
    except Paused:pass
    else:raise ValueError('native second commit boundary not reached')
    if common.sha256_file(unit)!=sha:raise ValueError('re-entry altered committed episode')
    for model in cfg['models']:
        row,a=common.episode_unit(run/'evaluation','evaluation',model+'|20287007')
        if row['steps']!=12 or row['endpoint_sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('native finite serving failed')
    report={'status':'PASS','runtime_sources':config.sources(),'pool_seed':20287007,'fresh_interval_used':False,
        'native_full_reset_episodes':2,'max_steps':12,'resume_preserved_committed_unit':True,
        'input_camera_pairing_verified':True,'teacher_action_queries':0,'training_updates':0,
        'scope':'native full-reset serving only; not a fresh development result','run':str(run)}
    common.write_json(run/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report)
    print('N24 NATIVE FULL-RESET PAIR AND RE-ENTRY PASS')

if __name__=='__main__':main()
