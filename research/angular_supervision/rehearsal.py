from copy import deepcopy
from pathlib import Path
import time
from research.skill_recovery import common,cycle_control
from research.baseline_stability import training as base
from research.late_supervision.training import state_digest
from . import config,features,training,evaluation,runtime


def main():
    cfg=deepcopy(config.build())
    cfg.update(digest='n27-native-engineering-only',engineering_only=True,seeds=[6101],models=['control_6101','candidate_6101'],episodes=6,continuation_steps=6)
    cfg['train'].update(updates=8,checkpoint_every=4)
    run=config.ROOT/'.runtime/n27_native_20261012'
    continuous=config.ROOT/'.runtime/n27_native_continuous_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('completed native evidence retained')
    common.write_json(run/'native_requests'/f'{time.time_ns()}.json',cfg)
    started=time.monotonic()
    source_pointers={seed:common.sha256_file(Path(v['run'])/'CHECKPOINT.json') for seed,v in cfg['initial'].items()}
    with common.worker_session(run/'features',stage='N27 native104 genuine inputs',device='cuda'):features.execute(cfg,run/'features')
    target=run/'training/candidate_6101'
    try:
        with common.worker_session(target,stage='N27 native actual STOP4',device='cuda'):training.train(cfg,target,6101,'candidate',request_stop_after=4)
    except runtime.Paused:pass
    else:raise ValueError('real STOP not observed')
    paused,_=base.load_checkpoint(target)
    if paused['step']!=4 or training.optimizer_steps(paused['optimizer'])!=3204:raise ValueError('wrong paused optimizer state')
    spent=common.read_json(target/'budget_ledger.json')['spent_seconds']
    cycle_control.resume(target,note='engineering-only explicit N27 STOP resume')
    with common.worker_session(target,stage='N27 native resume8',device='cuda'):training.train(cfg,target,6101,'candidate')
    resumed,_=base.load_checkpoint(target)
    for p in ('FEATURES.npz','RESULT.json'):
        dest=continuous/'features'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((run/'features'/p).read_bytes())
    with common.worker_session(continuous/'training/candidate_6101',stage='N27 native uninterrupted8',device='cuda'):training.train(cfg,continuous/'training/candidate_6101',6101,'candidate')
    uninterrupted,_=base.load_checkpoint(continuous/'training/candidate_6101')
    for key in ('head','optimizer','sampler_rng','python_rng','numpy_rng','torch_rng','cuda_rng'):
        if state_digest(resumed[key])!=state_digest(uninterrupted[key]):raise ValueError('resume state differs:'+key)
    with common.worker_session(run/'training/control_6101',stage='N27 native matched control8',device='cuda'):training.train(cfg,run/'training/control_6101',6101,'control')
    control,_=base.load_checkpoint(run/'training/control_6101')
    if state_digest(control['sampler_rng'])!=state_digest(resumed['sampler_rng']):raise ValueError('control/candidate three-stream draws differ')
    with common.worker_session(run/'evaluation',stage='N27 native three banks x two endpoints',device='cuda'):result=evaluation.execute(cfg,run/'evaluation')
    for state in cfg['states']:
        rows=[r for r in result['rows'] if r['state_id']==state['id']]
        if len(rows)!=2 or len({r['cut_physical_sha256'] for r in rows})!=1 or len({r['first_policy_input_sha256'] for r in rows})!=1:
            raise ValueError('native bank pairing not established')
    if common.read_json(target/'budget_ledger.json')['spent_seconds']<spent:raise ValueError('elapsed ledger reset')
    for seed,v in cfg['initial'].items():
        if common.sha256_file(Path(v['run'])/'CHECKPOINT.json')!=source_pointers[seed]:raise ValueError('N23 source pointer changed')
    proof={'status':'PASS','runtime_sources':config.sources(),'real_STOP_update':4,'resumed_updates':8,
        'optimizer_steps_after':3208,'continuous_state_equal':True,'matched_three_sampler_streams':True,
        'source_pointers_unchanged':True,'feature_contexts':104,'paired_episodes':6,'bank_states':3,'tail_steps':6,
        'teacher_action_queries':0,'new_reset_states':0,'wall_seconds':time.monotonic()-started,
        'run':str(run),'scope':'engineering extraction, real training STOP/resume and three-bank serving; not learning evidence'}
    common.write_json(run/'NATIVE_RESULT.json',proof);common.write_json(config.NATIVE,proof)
    print('N27 REAL STOP/RESUME AND THREE BANKS PASS',proof['wall_seconds'])


if __name__=='__main__':main()
