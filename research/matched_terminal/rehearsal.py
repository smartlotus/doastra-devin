from copy import deepcopy
from pathlib import Path
import numpy as np
from research.skill_recovery import common,cycle_control
from research.baseline_stability import training as base
from research.late_supervision.training import state_digest
from research.p1_closeout.runtime import Paused
from . import config,qualification,training,evaluation

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n23-native-engineering-only',seeds=[6101],models=['control_6101','candidate_6101'])
    cfg['train'].update(updates=8,checkpoint_every=4)
    run=config.ROOT/'.runtime/n23_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('preserve native completed evidence')
    control_run=cfg['retained_controls']['control_6101']['run']
    control_before=common.sha256_file(Path(control_run)/'CHECKPOINT.json')
    with common.worker_session(run/'features',stage='N23 native qualification'):qualification.execute(cfg,run/'features')
    target=run/'training/candidate_6101'
    try:
        with common.worker_session(target,stage='N23 native STOP',device='cuda'):training.train(cfg,target,6101,request_stop_after=4)
    except Paused:pass
    else:raise ValueError('real STOP did not pause the native candidate')
    checkpoint,_=base.load_checkpoint(target)
    if checkpoint['step']!=4 or not (target/'STOP').exists():raise ValueError('STOP checkpoint not established')
    spent=common.read_json(target/'budget_ledger.json')['spent_seconds']
    cycle_control.resume(target,note='engineering-only explicit resume of real N23 STOP')
    with common.worker_session(target,stage='N23 native resume',device='cuda'):training.train(cfg,target,6101)
    resumed,_=base.load_checkpoint(target)
    baseline_run=config.ROOT/'.runtime/n23_native_continuous_20261012'
    with common.worker_session(baseline_run/'features',stage='N23 uninterrupted native qualification'):qualification.execute(cfg,baseline_run/'features')
    with common.worker_session(baseline_run/'training/candidate_6101',stage='N23 uninterrupted eight updates',device='cuda'):training.train(cfg,baseline_run/'training/candidate_6101',6101)
    continuous,_=base.load_checkpoint(baseline_run/'training/candidate_6101')
    for key in ('head','optimizer','sampler_rng','torch_rng','cuda_rng','python_rng','numpy_rng'):
        if state_digest(resumed[key])!=state_digest(continuous[key]):raise ValueError('resume differs from continuous: '+key)
    if not np.array_equal(resumed['numpy_rng'][1],continuous['numpy_rng'][1]):raise ValueError('complete NumPy RNG differs')
    if common.read_json(target/'budget_ledger.json')['spent_seconds']<spent:raise ValueError('resume reset budget')
    cfg['max_steps']=612
    try:
        with common.worker_session(run/'evaluation',stage='N23 native retained-control/candidate pair',device='cuda'):evaluation.execute(cfg,run/'evaluation',stop_after=2)
    except Paused:pass
    else:raise ValueError('native pair boundary not reached')
    for model in cfg['models']:
        row,a=common.episode_unit(run/'evaluation','evaluation',model)
        if row['steps']!=612 or row['late_state_sha256']!=cfg['selection'][0]['late_state_sha256']:raise ValueError('native paired forward not established')
    if common.sha256_file(Path(control_run)/'CHECKPOINT.json')!=control_before:raise ValueError('retained control pointer rewritten')
    report={'status':'PASS','runtime_sources':config.sources(),'real_STOP_update':4,'resumed_updates':8,
        'optimizer_step_after':training.optimizer_steps(resumed['optimizer']),'continuous_state_equal':True,
        'original_sampler_restored':True,'retained_control_pointer_unchanged':True,
        'paired_episodes':2,'prefix_steps':600,'tail_steps':12,'teacher_action_queries':0,
        'budget_after_resume_seconds':common.read_json(target/'budget_ledger.json')['spent_seconds'],
        'scope':'native engineering training/resume and serving; not scientific learning evidence','run':str(run)}
    common.write_json(run/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report)
    print('N23 REAL STOP/RESUME AND MATCHED NATIVE PAIR PASS')

if __name__=='__main__':main()
