from copy import deepcopy
from pathlib import Path
import time
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,runner


def main():
    cfg=deepcopy(config.build());cfg.update(digest='n28-native-engineering-only',engineering_only=True,models=['candidate_6101'],episodes=2,continuation_steps=12)
    run=config.ROOT/'.runtime/n28_native_20261012';child=run/'evaluation'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('completed N28 native retained')
    common.write_json(run/'native_requests'/f'{time.time_ns()}.json',cfg);start=time.monotonic()
    before={m:common.sha256_file(Path(v['run'])/'CHECKPOINT.json') for m,v in cfg['endpoints'].items()}
    try:
        with common.worker_session(child,stage='N28 native STOP after teacher block',device='cuda'):runner.execute(cfg,child,request_stop=True)
    except Paused:pass
    else:raise ValueError('actual STOP not observed')
    spent=common.read_json(child/'budget_ledger.json')['spent_seconds']
    if not (child/'STOP').exists() or list((child/'units/evaluation').glob('*.json')):raise ValueError('native incomplete episode boundary wrong')
    cycle_control.resume(child,note='explicit N28 engineering replay resume')
    with common.worker_session(child,stage='N28 native complete teacher block then student',device='cuda'):result=runner.execute(cfg,child)
    for cell in cfg['states']:
        row,a=common.episode_unit(child,'evaluation','candidate_6101|'+cell['id']);cut=cell['cut_step']
        block=runner.teacher_block(cfg,cell)
        if row['steps']!=cut+12 or not np.array_equal(a['action_xy'][cut:cut+6],block):raise ValueError('native teacher block not executed')
        idx=list(a['captured_replan_steps']).index(cut+6)
        if not np.array_equal(a['captured_predicted_chunks'][idx],a['raw_predicted_chunks'][idx]):raise ValueError('subsequent student block changed')
    receipts={p.name:common.sha256_file(p) for p in (child/'units/evaluation').glob('*')}
    with common.worker_session(child,stage='N28 native committed-unit reentry',device='cuda'):runner.execute(cfg,child)
    if receipts!={p.name:common.sha256_file(p) for p in (child/'units/evaluation').glob('*')}:raise ValueError('committed episode rewritten')
    for m,v in cfg['endpoints'].items():
        if before[m]!=common.sha256_file(Path(v['run'])/'CHECKPOINT.json'):raise ValueError('fixed N27 endpoint changed')
    if common.read_json(child/'budget_ledger.json')['spent_seconds']<spent or (child/'teacher_query_ledger.json').exists():raise ValueError('elapsed reset or new teacher sampling')
    proof={'status':'PASS','runtime_sources':config.sources(),'bank_states':2,'paired_cut_admission':True,'teacher_then_student_actions':True,
        'actual_STOP_after_first_teacher_block':True,'episode_replay_completed':True,'committed_receipts_unchanged':True,'source_endpoints_unchanged':True,
        'teacher_action_queries':0,'training_updates':0,'new_reset_states':0,'wall_seconds':time.monotonic()-start,'run':str(run),
        'scope':'native two-bank one-block purity and actual episode STOP/re-entry; no arbitrary-instruction simulation snapshot or scientific recovery'}
    common.write_json(run/'NATIVE_RESULT.json',proof);common.write_json(config.NATIVE,proof);print('N28 ONE BLOCK/REAL STOP/EPISODE REPLAY PASS',proof['wall_seconds'])


if __name__=='__main__':main()
