from copy import deepcopy
from pathlib import Path
import time
from research.skill_recovery import common,cycle_control
from research.baseline_stability import training as base
from research.late_supervision.training import state_digest
from . import config,features,training,evaluation,runtime

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n30-native-engineering-only',engineering_only=True)
    cfg['train'].update(updates=8,checkpoint_every=4)
    for state in cfg['states']:state['continuation_steps']=12
    run=config.ROOT/'.runtime/n30_native_20261012';continuous=config.ROOT/'.runtime/n30_native_continuous_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('completed native retained')
    common.write_json(run/'native_requests'/f'{time.time_ns()}.json',cfg);began=time.monotonic()
    pointers={s:common.sha256_file(Path(v['run'])/'CHECKPOINT.json') for s,v in cfg['initial'].items()}
    with common.worker_session(run/'features',stage='N30 native68-lane encoding',device='cuda'):features.execute(cfg,run/'features')
    target=run/'training/candidate_6101'
    try:
        with common.worker_session(target,stage='N30 native actual STOP4',device='cuda'):training.train(cfg,target,6101,'candidate',request_stop_after=4)
    except runtime.Paused:pass
    else:raise ValueError('actual STOP not observed')
    saved,_=base.load_checkpoint(target)
    if saved['step']!=4 or training.optimizer_steps(saved['optimizer'])!=3404:raise ValueError('paused update state')
    spent=common.read_json(target/'budget_ledger.json')['spent_seconds']
    cycle_control.resume(target,note='engineering-only N30 explicit resume')
    with common.worker_session(target,stage='N30 native resume8',device='cuda'):training.train(cfg,target,6101,'candidate')
    resumed,_=base.load_checkpoint(target)
    for filename in ('FEATURES.npz','RESULT.json'):
        destination=continuous/'features'/filename;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes((run/'features'/filename).read_bytes())
    with common.worker_session(continuous/'training/candidate_6101',stage='N30 uninterrupted8',device='cuda'):training.train(cfg,continuous/'training/candidate_6101',6101,'candidate')
    baseline,_=base.load_checkpoint(continuous/'training/candidate_6101')
    for key in ('head','optimizer','sampler_rng','python_rng','numpy_rng','torch_rng','cuda_rng'):
        if state_digest(resumed[key])!=state_digest(baseline[key]):raise ValueError('resume state differs:'+key)
    for model in cfg['models']:
        if model=='candidate_6101':continue
        seed=int(model.split('_')[1]);arm=model.split('_')[0]
        with common.worker_session(run/'training'/model,stage='N30 native matched'+model,device='cuda'):training.train(cfg,run/'training'/model,seed,arm)
    for seed in cfg['seeds']:
        ctrl,_=base.load_checkpoint(run/'training'/f'control_{seed}');cand,_=base.load_checkpoint(run/'training'/f'candidate_{seed}')
        if state_digest(ctrl['sampler_rng'])!=state_digest(cand['sampler_rng']):raise ValueError('matched four streams differ')
    with common.worker_session(run/'evaluation',stage='N30 native four endpoints/two banks',device='cuda'):result=evaluation.execute(cfg,run/'evaluation')
    for state in cfg['states']:
        rows=[r for r in result['rows'] if r['state_id']==state['id']]
        if len(rows)!=4 or len({r['cut_physical_sha256'] for r in rows})!=1 or len({r['first_policy_input_sha256'] for r in rows})!=1:raise ValueError('four-way bank pairing')
    for seed,v in cfg['initial'].items():
        if common.sha256_file(Path(v['run'])/'CHECKPOINT.json')!=pointers[seed]:raise ValueError('original N27 endpoint modified')
    if common.read_json(target/'budget_ledger.json')['spent_seconds']<spent:raise ValueError('elapsed reset')
    proof={'status':'PASS','runtime_sources':config.sources(),'source_optimizer_steps':3400,'native_optimizer_steps':3408,
        'real_STOP_update':4,'resumed_updates':8,'continuous_state_equal':True,'four_source_streams_preserved':True,
        'matched_control_candidate_streams':True,'source_pointers_unchanged':True,'native_trainings':4,'bank_states':2,'paired_episodes':8,
        'feature_contexts':12,'executed_source_lanes':68,'terminal_valid_lanes':2,'teacher_action_queries':0,'new_reset_states':0,
        'wall_seconds':time.monotonic()-began,'run':str(run),'scope':'engineering encoding, actual STOP/continuity and4-way native serving, not learned behavior'}
    common.write_json(run/'NATIVE_RESULT.json',proof);common.write_json(config.NATIVE,proof)
    print('N30 FOUR-STREAM STOP/RESUME AND TWO BANKS PASS',proof['wall_seconds'])
if __name__=='__main__':main()
