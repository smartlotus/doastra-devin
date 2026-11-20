"""Read saved identities and emit a reviewable draft; never allocate or train.

Runtime metadata is parsed from data.pkl using primitive pickle opcodes only.
No unpickling, Torch import, tensor decoding or policy construction occurs.
"""
import hashlib
import json
from pathlib import Path
import pickletools
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/project_status_20261028/b1_objective016'
SCREEN=ROOT/'reports/kaggle_adapter_20261024/b1_exposure_screen_output001/b1_exposure_screen001'
SCHEDULE=ROOT/'.runtime/b1_exposure_screen_20261025/SCHEDULE.json'
INPUTS={}


def digest(path):
    path=Path(path)
    with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    row={'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha}
    INPUTS[row['path']]=row
    return sha


def read(path):
    digest(path)
    return json.loads(Path(path).read_bytes())


def primitive_runtime(data):
    """Decode only the runtime dictionary, refusing object/reducer opcodes there."""
    ops=list(pickletools.genops(data));memo={};atom=None;start=None
    scalar={'BINUNICODE','SHORT_BINUNICODE','UNICODE','BINFLOAT','BININT','BININT1','BININT2'}
    for i,(op,arg,_) in enumerate(ops):
        if op.name in scalar:atom=arg
        elif op.name in ('BINPUT','LONG_BINPUT'):memo[arg]=atom
        elif op.name in ('BINGET','LONG_BINGET'):atom=memo.get(arg)
        else:atom=None
        if op.name in scalar and arg=='runtime':start=i+1;break
    if start is None:raise ValueError('Missing historical runtime')
    stack=[];mark=object()
    for op,arg,_ in ops[start:]:
        name=op.name
        if name in ('BINPUT','LONG_BINPUT'):
            if stack:memo[arg]=stack[-1]
        elif name=='EMPTY_DICT':stack.append({})
        elif name=='MARK':stack.append(mark)
        elif name in scalar:stack.append(arg)
        elif name in ('BINGET','LONG_BINGET'):
            value=memo[arg]
            if not isinstance(value,(str,int,float,bool,type(None))):raise ValueError('Nonprimitive reference')
            stack.append(value)
        elif name=='SETITEMS':
            index=max(i for i,v in enumerate(stack) if v is mark)
            pairs=stack[index+1:];del stack[index:]
            if len(pairs)%2 or not isinstance(stack[-1],dict):raise ValueError('Malformed metadata')
            stack[-1].update(zip(pairs[::2],pairs[1::2]))
            if len(stack)==1:return stack[0]
        else:raise ValueError('Nonprimitive runtime opcode: '+name)
    raise ValueError('Incomplete runtime metadata')


def prepare():
    INPUTS.clear()
    previous=read(ROOT/'reports/project_status_20261028/b1_target_science015/RESULT.json')
    acceptance=read(ROOT/'reports/kaggle_adapter_20261024/B1_EXPOSURE_SCREEN_ACCEPTANCE_001.json')
    receipt=read(SCREEN/'ARCHIVE.json')
    if digest(SCREEN/'RESULTS.tar')!=receipt['sha256'] or receipt['sha256']!=acceptance['archive_sha256']:
        raise ValueError('Historical screen archive differs')
    raw_schedule=SCHEDULE.read_bytes();schedule=read(SCHEDULE)
    if hashlib.sha256(raw_schedule).hexdigest()!='7208f067f740999d79a9c111f272802596e6051ec1461180e3ccfb7728de2414':
        raise ValueError('Original schedule differs')
    if (schedule['seed'],len(schedule['uniform']),len(schedule['anchors']))!=(1945001,4000,908):
        raise ValueError('Original schedule scope differs')
    with tarfile.open(SCREEN/'RESULTS.tar') as t:
        def doc(name):
            raw=t.extractfile(name).read()
            if hashlib.sha256(raw).hexdigest()!=receipt['members'][name]:raise ValueError('Historical document differs')
            return json.loads(raw)
        terminal=doc('result/TERMINAL.json')
        initial=doc('result/uniform_INITIAL.json')
        if initial!=doc('result/mixed_INITIAL.json'):raise ValueError('Old initializer mismatch')
        if terminal['status']!='COMPLETE_TRAINING_FIT_SCREEN_ONLY' or terminal['decision']['decision']!='STOP_EXACT_SCREEN':
            raise ValueError('Original stop state differs')
        member='result/uniform_FINAL.pt'
        with t.extractfile(member) as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=receipt['members'][member]:raise ValueError('Old control state differs')
        with zipfile.ZipFile(t.extractfile(member)) as z:
            pkl=[n for n in z.namelist() if n.endswith('/data.pkl')]
            if len(pkl)!=1:raise ValueError('Ambiguous state metadata')
            runtime=primitive_runtime(z.read(pkl[0]))
        rows=[doc(f'result/uniform_{i:04d}.json') for i in range(908)]
    from research.b1_exposure_screen_20261025.worker import aggregate
    from .arm import early_retained_dx
    control=aggregate(rows,schedule['anchors'])
    from research.b1_exposure_screen_20261025.screen_readback import same_metrics
    if not same_metrics(control,acceptance['metrics']['uniform']):raise ValueError('Old control arithmetic differs')
    early=early_retained_dx(rows)
    if abs(early-previous['old_screen_numeric_reanalysis']['metrics']['uniform']['proxy_equal_episode_mae']['retained/first16']['mae'][0])>1e-12:
        raise ValueError('Original first16 boundary differs')
    binding=read(ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json')
    reused={};source_drift=[]
    for name,expected in binding['source_members'].items():
        if name.startswith('research/') and name.endswith('.py'):
            actual=digest(ROOT/name)
            if actual!=expected:
                frozen=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/source'/name
                if digest(frozen)!=expected:raise ValueError('Original source unavailable: '+name)
                source_drift.append({'path':name,'current_sha256':actual,'required_sha256':expected,
                                     'pack_from':frozen.relative_to(ROOT).as_posix()})
            reused[name]=expected
    old=ROOT/'.runtime/b1_offline_compare_20261024/inputs001'
    for name in ('RECIPE.json','STATS.json','TASK_CONTRACT.json','TRAINING_CONTRACT.json',
                 'frozen_model/vendor_model.py','frozen_model/vendor_data.py','frozen_model/control_memory.py'):
        path=old/'first_inference'/name
        expected=binding['source_members']['inputs/first_inference/'+name]
        if digest(path)!=expected:raise ValueError('Original package drift: '+name)
    state=ROOT/'.runtime/kaggle_adapter_20261024/b1_state_readback001/state.tar'
    if digest(state)!=binding['assets']['state.bin']['sha256']:raise ValueError('Original initializer archive differs')
    with tarfile.open(state) as t:
        members=[m for m in t if m.name.endswith('.pt')]
        if len(members)!=1:raise ValueError('Ambiguous initializer')
        with t.extractfile(members[0]) as f:state_member_sha=hashlib.file_digest(f,'sha256').hexdigest()
    if state_member_sha!='3076af95e006d57167f1e0dd725beb5876e68e6d5005ed0b8475f970a6fc0d14':
        raise ValueError('Original initializer member differs')
    contract=read(ROOT/'.runtime/b1_exposure_screen_20261025/staged_training001/cubeplace_contract.json')
    manifest=read(ROOT/'.runtime/b1_exposure_screen_20261025/staged_training001/manifest.json')
    actions={};data=ROOT/'.runtime/b1_exposure_screen_20261025/staged_training001'
    import numpy as np
    by_id={e['id']:e for e in contract['episodes']}
    for k in contract['data']['expanded_ids']:
        r=by_id[k]['files']['action'];path=data/r['path']
        if digest(path)!=r['sha256']:raise ValueError('Original action array differs')
        actions[k]=np.load(path,allow_pickle=False)
    for row,anchor in zip(rows,schedule['anchors']):
        if row['target']!=actions[anchor['episode_id']][anchor['frame']].tolist():raise ValueError('Original readout target differs')
    std=contract['stats']['action']['std'];mean=contract['stats']['action']['mean']
    draft={
        'status':'SCIENTIFIC_DRAFT_NOT_ADMITTED_NOT_LAUNCHED',
        'scope':'B1_DX4_FIXED_UNIFORM_1000_UPDATE_ARM_20261028',
        'authority':'Root decides new scientific scope under USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        'question':'Does increasing dx reconstruction allocation improve lateral fit at fixed observation/target exposure without retention loss?',
        'initializer':{'model':'dose120_seed886101','original_updates':10000,
                       'archive_sha256':binding['assets']['state.bin']['sha256'], 'member_sha256':state_member_sha},
        'schedule':{'path':SCHEDULE.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(raw_schedule).hexdigest(),
                    'branch':'uniform','seed':1945001,'windows':4000,'updates':1000,'batch_size':4,'horizon':16,
                    'new_sampler_draws':0,'mixed_branch_allowed':False},
        'intervention':{'only_changed_parameter':'valid_raw_abs_dx_gt_0.2_reconstruction_multiplier',
                        'control':1.0,'candidate':4.0,'threshold':0.2,'strict_greater_than':True,
                        'other_channel_multipliers':[1.0,1.0,1.0],
                        'denominator':'B*16*4 including padded slots (256 at B=4)',
                        'kl_weight':10.0,'normalization_mean':mean,'normalization_std':std},
        'unchanged':['model/optimizer/RNG initializer','frozen model/data/control-memory source',
                     '120 training episodes, stats, images and causal teacher history','all 4000 uniform starts in exact order',
                     'target chunks, padding mask, posterior sampling and RNG stream','AdamW1e-4/weight_decay1e-4/clipnorm10',
                     'fp32, no AMP, no scheduler, no gradient accumulation','KL10 and all-slot denominator',
                     'fixed final1000 endpoint and original908 raw lane0 anchor readout'],
        'control_reuse':{'status':'CONDITIONAL_EXACT_RUNTIME_AND_INITIALIZER_REUSE',
                         'historical_identity_verified':True,'future_runtime_verified':False,
                         'runtime':runtime,'all_package_versions':manifest['runtime']['versions'],
                         'lerobot_source_hashes':manifest['runtime']['lerobot_source_hashes'],
                         'initial_fingerprints':initial,'metrics':control,
                         'first16_retained_dx_mae':early,'original_archive_sha256':receipt['sha256'],
                         'runtime_metadata_read':'uniform_FINAL.pt data.pkl primitives only; no unpickle/tensor materialization',
                         'if_mismatch':'Do not call one-arm comparison single-factor. Minimal correction is a separately frozen fresh uniform+dx4 pair, each1000 updates on the same exact initializer/schedule/current runtime; not authorized or launched by this draft.'},
        'gates':{'lateral_control_gt':0.01,'lateral_candidate_at_most_control_times':0.8,
                 'all_four_retained_channels':'candidate <= control+max(0.01,0.05*control)',
                 'retained_channel_limits':[x+max(.01,.05*x) for x in control['retained']],
                 'first16_retained_anchors':120,'first16_retained_frames':'frame < 16, retained group',
                 'first16_retained_dx_mae_limit':early+.01,
                 'miss':'STOP_EXACT_NEW_ARM; no rescue updates/seed search/threshold changes'},
        'readout':{'new_anchor_predictions':908,'new_baseline_predictions':0,'new_control_training':0,
                   'policy_constructions':1,'new_native_episodes':0,'independent_confirmation':False,
                   'definition':'Original anchor order; fresh first raw action with original teacher causal memory; per-episode then macro MAE. No clip and no new anchor selection.'},
        'budget_draft':{'provider_total_seconds':2400,'closeout_reserve_seconds':900,
                        'original_operation_guard_seconds':300,'scientific_window_seconds':1200,
                        'arithmetic_setup_room_seconds':300,'production_admitted':False,
                        'blocker':'Cold environment/staging and complete original persistence/consumer timing are not bounded within remaining300s. Historical3900s exposure wrapper and1800s setup cannot be reused as a2400s admission. Do not lower guards or reset cumulative clock.'},
        'reuse_source_hashes':reused,
        'current_checkout_source_drift':source_drift,
        'packet_requirement':'Use old source closure bytes plus this new module. Backend rejects changed reused bytes, including research/__init__.py; current checkout is not the production packet.',
        'not_claimed':['training executed','student behavior improved','independent generalization','method effectiveness','production provider readiness'],
    }
    # Only fixed local output paths; idempotent reruns verify rather than overwrite.
    REPORT.mkdir(parents=True,exist_ok=True)
    documents={'CONTRACT_DRAFT.json':draft,'INPUT_MANIFEST.json':list(INPUTS.values())}
    for name,value in documents.items():
        path=REPORT/name
        if path.exists():
            if json.loads(path.read_bytes())!=value:raise ValueError('Existing draft changed: '+name)
        else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return draft,actions,schedule


if __name__=='__main__':
    draft,_,_=prepare()
    print(json.dumps({'status':draft['status'],'runtime':draft['control_reuse']['runtime'],
                      'first16_limit':draft['gates']['first16_retained_dx_mae_limit'],
                      'input_files':len(INPUTS)}))
