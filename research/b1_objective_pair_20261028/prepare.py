"""Freeze a new same-VM pair candidate using saved inputs; never launch."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
REPORT=ROOT/'reports/project_status_20261028/b1_objective017'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def prepare():
    old_path=ROOT/'reports/project_status_20261028/b1_objective016/CONTRACT_DRAFT.json'
    old=json.loads(old_path.read_bytes())
    old_inputs=ROOT/'reports/project_status_20261028/b1_objective016/INPUT_MANIFEST.json'
    inputs=json.loads(old_inputs.read_bytes())
    # Reuse proved saved-data inputs; exclude source identities deliberately
    # superseded by this matched new closure. No images or weights are decoded.
    accepted=[]
    for row in inputs:
        p=row['path']
        if p.endswith('.npy') or p.endswith('state.tar') or p.endswith('SCHEDULE.json') or p.endswith('cubeplace_contract.json') or p.endswith('staged_training001/manifest.json'):
            path=ROOT/p
            if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
                raise ValueError('Saved input changed: '+p)
            accepted.append(row)
    required={old['schedule']['path'],'.runtime/kaggle_adapter_20261024/b1_state_readback001/state.tar'}
    if not required.issubset({r['path'] for r in accepted}):raise ValueError('Initializer/schedule binding missing')
    source_names=set(old['reuse_source_hashes'])
    source_names.update({
        'research/b1_objective_weight_20261028/__init__.py',
        'research/b1_objective_weight_20261028/objective.py',
        'research/b1_objective_weight_20261028/arm.py',
        'research/b1_exposure_screen_20261025/screen_readback.py',
        'research/b1_exposure_screen_20261025/readback.py'})
    source_names.update(p.relative_to(ROOT).as_posix() for p in HERE.glob('*.py'))
    binding={n:sha(ROOT/n) for n in sorted(source_names)}
    manifest=json.loads((ROOT/'.runtime/b1_exposure_screen_20261025/staged_training001/manifest.json').read_bytes())
    inference=ROOT/'.runtime/b1_offline_compare_20261024/inputs001/first_inference'
    package={p.relative_to(inference).as_posix():sha(p) for p in inference.rglob('*')
             if p.is_file() and p.suffix not in ('.pyc',) and '__pycache__' not in p.parts}
    screen=ROOT/'reports/kaggle_adapter_20261024/b1_exposure_screen_output001/b1_exposure_screen001'
    receipt=json.loads((screen/'ARCHIVE.json').read_bytes())
    if sha(screen/'RESULTS.tar')!=receipt['sha256']:raise ValueError('Original timing archive differs')
    with tarfile.open(screen/'RESULTS.tar') as t:
        timing={}
        for name in ('CHILD_STARTED.json','CHILD_EXIT.json','result/TERMINAL.json'):
            raw=t.extractfile(name).read()
            if hashlib.sha256(raw).hexdigest()!=receipt['members'][name]:raise ValueError('Original timing member differs')
            timing[name]=json.loads(raw)
    elapsed=timing['CHILD_EXIT.json']['elapsed_seconds'];final=timing['result/TERMINAL.json']
    if (timing['CHILD_EXIT.json']['returncode']!=0 or final['updates']!={'uniform':1000,'mixed':1000} or
        final['prediction_returns']!=2724):raise ValueError('Historical timing scientific scope differs')
    contract={
        'status':'FROZEN_SCIENTIFIC_CANDIDATE_NOT_PRODUCTION_ADMITTED_NOT_LAUNCHED',
        'scope':'B1_SAME_VM_UNIFORM_DX4_PAIR_20261028_017',
        'authority':'Root explicitly adopted same-VM fresh pair in task017, under USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; no launch delegated',
        'question':'At exactly matched observations and starts, does dx reconstruction allocation improve lateral training fit without retention failure?',
        'arms':['uniform','dx4'],'execution_order':['uniform','dx4'],
        'initializer':old['initializer'],
        'restoration':{'independent_policy_constructions':2,'independent_optimizer_constructions':2,
                       'restore_model_optimizer_and_all_rng_before_each_arm':True,
                       'method':'original restore_pair_state deep copies model/optimizer and restores Python/NumPy/Torch/all CUDA RNG',
                       'pairwise_fingerprint_equality_required':['model','optimizer','rng'],
                       'historical_runtime_equality_required':False,'same_current_runtime_required':True},
        'schedule':{**old['schedule'],'branch':'uniform','windows_per_arm':4000,'updates_per_arm':1000,
                    'total_new_updates':2000,'total_window_consumptions':8000,'new_sampler_draws':0},
        'intervention':old['intervention'],
        'runtime_requirements':{'python_major_minor':'3.13','platform':'Linux','device':'Tesla T4','cuda':'12.8',
                                'versions':manifest['runtime']['versions'],
                                'lerobot_source_hashes':manifest['runtime']['lerobot_source_hashes'],
                                'runtime_binding':'Capture actual runtime before first restore; require equal recorded runtime before both arms in one backend/VM. Python patch/kernel need not equal old control.'},
        'source_binding':binding,
        'inference_package_files':package,
        'readout':{'anchors_per_endpoint':908,'new_endpoint_predictions':1816,'new_baseline_probes':0,
                   'new_native_episodes':0,'independent_confirmation':False,
                   'source':'Original saved908-anchor order, fresh raw lane0 with teacher causal memory; inference restores RNG',
                   'aggregation':'Within episode then equally across episodes; no clipping or endpoint selection'},
        'gates':{'reference':'The new same-VM uniform endpoint, never the historical uniform metrics',
                 'lateral_control_mae_gt':0.01,'lateral_candidate_mae_at_most_control_times':0.8,
                 'retention_all_four_channels':'candidate <= new_control+max(0.01,0.05*new_control)',
                 'first16_retained_dx_mae_absolute_limit':old['gates']['first16_retained_dx_mae_limit'],
                 'first16_retained_anchor_count':120,
                 'first16_bound_origin':'Keep016 absolute boundary unchanged, not rebased to a worse new control; new control first16 is also reported',
                 'miss':'STOP_EXACT_NEW_PAIR; no rescue updates/seed/checkpoint/threshold search'},
        'budget':{'provider_total_seconds':2400,'setup_seconds':900,'closeout_reserve_seconds':900,
                  'original_operation_guard_seconds':300,'whole_child_scientific_window_seconds':600,
                  'supervisor_main_seconds':570,'shutdown_grace_seconds':30,
                  'provider_clock':'Original absolute clock, never reset per arm or child stage',
                  'automatic_replay':False,'old_run_budget_changed':False,'production_admitted':False},
        'timing_basis':{'archive_sha256':receipt['sha256'],'original_child_elapsed_seconds':elapsed,
                        'original_inner_science_elapsed_seconds':final['elapsed_seconds'],
                        'original_updates':2000,'original_anchor_returns':2724,
                        'new_updates':2000,'new_anchor_return_cap':1816,
                        'child_started_vm_monotonic':timing['CHILD_STARTED.json']['started_monotonic'],
                        'interpretation':'Root selects600s child envelope, over3x observed187.124s for a larger old2000-update/2724-prediction workload.900s setup is a finite candidate budget;377.603 is VM monotonic position, not a measured full cold-setup duration or a future upper bound.'},
        'production_missing':[
            'Root must bind this new entry/source/candidate into the existing old-screen dataset/runtime/supervisor path under one real2400s provider clock; no provider integration executed here.',
            'Actual environment/source/data staging must finish before900s, leaving the full600s child and900s closeout. Historical377.603 VM monotonic value is not a guaranteed setup bound.',
            'Actual complete ACT child must close within600s; observed187.124s supports this candidate envelope, not a universal runtime guarantee.',
            'Complete original publication/full independent readback/consumer/host closure and release must fit900s closeout while preserving original300s guards; no new transport wrapper or lowered guard is supplied.',
            'Actual target VM runtime/source/data identities and current provider/credential/resource ownership are Root-only and unobserved by this department.'
        ],
        'exit_condition':'Deliver CPU Torch mechanics, initializer/RNG isolation, exact saved schedule consistency and candidate module; if full lifecycle missing, stop without qualification VM or dispatch.',
        'unchanged_016':{'contract_sha256':sha(old_path),'input_manifest_sha256':sha(old_inputs),
                        'weighted_forward_sha256':sha(ROOT/'research/b1_objective_weight_20261028/objective.py')},
        'not_claimed':['full ACT CPU/CUDA execution','training completed','student learned','method effective','provider admitted','runtime released']}
    canonical=json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    contract['candidate_id']=hashlib.sha256(canonical).hexdigest()
    accepted.extend({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in (old_path,old_inputs))
    accepted.extend({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in (screen/'ARCHIVE.json',screen/'RESULTS.tar'))
    REPORT.mkdir(parents=True,exist_ok=True)
    for name,value in [('CONTRACT_CANDIDATE.json',contract),('INPUT_MANIFEST.json',accepted)]:
        path=REPORT/name
        if path.exists():
            if json.loads(path.read_bytes())!=value:raise ValueError('Candidate output changed: '+name)
        else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return contract


if __name__=='__main__':
    c=prepare();print(json.dumps({'status':c['status'],'candidate_id':c['candidate_id'],'missing':c['production_missing']},indent=2))
