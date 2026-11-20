from copy import deepcopy
from pathlib import Path
import numpy as np
from research.skill_recovery import common,cycle_control
from research.p1_closeout.contract import digest
from research.angular_supervision.runtime import Paused
from . import config,runner


def main(repair=False):
    cfg=config.build()
    cfg.update(resets=cfg['resets'][:1],episodes=1,max_steps=12,max_teacher_attempts=7,
        max_eval_attempts=4,cost={'warmup':0,'repeats':2,'precision':'float32','scope':cfg['cost']['scope']},
        scope='isolated actual DDIM25 engineering acceptance; not scientific evidence')
    cfg['digest']=digest(cfg)
    base=config.ROOT/('.runtime/paper_sampler_native_20261012_v3' if repair else '.runtime/paper_sampler_native_20261012_v2')
    continuous=base/'continuous';paused=base/'paused'
    if continuous.exists() or paused.exists():
        raise ValueError('native acceptance directories exist; retain them and inspect before a new version')
    with common.worker_session(continuous,stage='paper sampler native continuous',device='cuda'):
        first=runner.execute(cfg,continuous)
    try:
        with common.worker_session(paused,stage='paper sampler native requested pause',device='cuda'):
            runner.execute(cfg,paused,pause_after_first_query=True)
    except Paused:
        pass
    else:
        raise ValueError('native STOP was not honored')
    key=f'ddim25|home|{cfg["resets"][0]["seed"]}'
    before=common.episode_unit(paused,'evaluation',key)
    count_before=common.read_json(paused/'teacher_query_ledger.json')['evaluation']
    if before is None or count_before!=2:
        raise ValueError('pause did not preserve the finite native episode')
    cycle_control.resume(paused,note='isolated native exact resume explicitly authorized by publication goal')
    with common.worker_session(paused,stage='paper sampler native exact resume',device='cuda'):
        second=runner.execute(cfg,paused)
    left=common.episode_unit(continuous,'evaluation',key)[1]
    right=common.episode_unit(paused,'evaluation',key)[1]
    errors={k:float(np.max(np.abs(left[k].astype(float)-right[k].astype(float)))) for k in left}
    if any(v>1e-8 for v in errors.values()):
        raise ValueError('continuous/pause native trajectories differ: '+str(errors))
    if second['ledger']['evaluation']!=count_before or first['ledger']['attempted']!=5 or second['ledger']['attempted']!=5:
        raise ValueError('completed native work was repeated or cost accounting drifted')
    for run in (continuous,paused):
        units=sorted((run/'units/teacher_queries').glob('*.json'),key=lambda p:common.read_json(p)['row']['query_index'])
        raws=[]
        for p in units:
            raw=common.episode_unit(run,'teacher_queries',common.read_json(p)['key'])[1]['raw16']
            raws.append(raw[1:7].astype(np.float32))
        if not np.array_equal(np.concatenate(raws),common.episode_unit(run,'evaluation',key)[1]['action_xy']):
            raise ValueError('actual raw-slice execution mismatch')
    proof_path=config.ROOT/'reports/paper_sampler_20261012/repair_001/NATIVE_ACCEPTANCE.json' if repair else config.NATIVE
    common.write_json(proof_path,{'status':'PASS','sources':config.sources(),'native_cfg_digest':cfg['digest'],
        'continuous_run':str(continuous),'paused_run':str(paused),'max_abs_trace_errors':errors,
        'each_run_attempts':5,'total_actual_denoising_attempts':10,'NFE':25,
        'pause_requested_after_first_query':True,'episode_completed_before_pause':True,
        'committed_episode_repeated_on_resume':False,'real_sampler_and_simulator':True,
        'scope':'12 controls x2, one retained engineering reset, real 3-call small cost probes; not full100episode science or physical robot'})
    print('Actual DDIM25 native STOP/resume PASS; 10 attempted calls across two engineering runs.')
    return 0
