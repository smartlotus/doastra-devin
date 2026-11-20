"""C002 preparation identity; scientific execution requires a later bounded run package."""
from pathlib import Path
from copy import deepcopy
import hashlib,json
from research.skill_recovery import common

ROOT=common.ROOT
PLAN=ROOT/'plans/20261016_multiroot_correction'
RUN=ROOT/'runs/multiroot_correction_20261016'
REPORT=ROOT/'reports/l1_coordination_20261016'
LEGACY_PREPARED=PLAN/'CONTRACT_PREPARED.json'
BASE_PREPARED=PLAN/'CONTRACT_PREPARED_V2.json'
PREPARED=PLAN/'CONTRACT_PREPARED_V3.json'
FROZEN=PLAN/'CONTRACT_FROZEN_V3.json'
LABEL='多root纠正能力校准'
MODELS=('control_6101','candidate_6101','candidate_6102','control_6102')
TRAIN_IDS={6101:list(range(2306101600,2306101612)),6102:list(range(2306101612,2306101624))}
DEV_IDS=list(range(2306101700,2306101740))
PHASE_SECONDS=dict(source=900,expert=5400,features=1200,training=1200,pool=300,evaluation=5400,retention=600)
CAPS=dict(live_controls=85272,live_substeps=4263600,trial_controls=240072,trial_substeps=12003600,
    rendered_pairs=85446,student_calls=13760,conditioning_windows=2820,optimizer_attempts=900,
    resets=64,native_restores=110,backends=16,encoder_loads=10,expert_attempts=12,
    planning_sweeps=120,candidate_attempts=5760,trial_copies=5772,qualification_controls=72)
PHASE_CAPS=dict(source=dict(live_controls=1872,student_calls=312,resets=24),
    expert=dict(live_controls=2880,trial_controls=240072,qualification_controls=72,expert_attempts=12),
    features=dict(conditioning_windows=2820),training=dict(optimizer_attempts=900),pool=dict(resets=40),
    evaluation=dict(live_controls=80000,student_calls=13360),retention=dict(live_controls=520,student_calls=88))

def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def source_key(seed,root):return f'{seed}|visit|{root}'

def inventory(evidence):
    """Refresh only registered metadata; never open reserved confirmation trajectories."""
    proposed=set(DEV_IDS+[v for roots in TRAIN_IDS.values() for v in roots]);collisions=[]
    hashes=set(evidence['root_inventory']['known_initial_hashes']);pins={}
    paths=set(ROOT.joinpath('plans').rglob('*CONTRACT*.json'))
    paths.update(ROOT.joinpath('runs').glob('*/RESETS_MATERIALIZED.json'))
    paths.update(ROOT.joinpath('runs').glob('*/*/RESETS_MATERIALIZED.json'))
    paths.update(ROOT/n for n in evidence['root_inventory']['pins'])
    def walk(x,name):
        if type(x) is int and x in proposed:collisions.append(name)
        if isinstance(x,str) and x.isdecimal() and int(x) in proposed:collisions.append(name)
        if isinstance(x,list):
            for v in x:walk(v,name)
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('initial_state_sha256','initial_physical_sha256') and isinstance(v,str) and len(v)==64:hashes.add(v)
                walk(k,name);walk(v,name)
            for lo,hi in [('low','high'),('base_seed','max_probe'),('base','max_probe')]:
                if type(x.get(lo)) is int and type(x.get(hi)) is int:
                    end=x[hi] if hi=='high' else x[lo]+x[hi]-1
                    if any(x[lo]<=v<=end for v in proposed):collisions.append(name)
    for p in sorted(paths):
        if p.is_relative_to(PLAN):continue
        name=p.relative_to(ROOT).as_posix();walk(common.read_json(p),name);pins[name]=common.sha256_file(p)
    if collisions:raise ValueError('proposed root collision: '+repr(sorted(set(collisions))))
    return dict(files_checked=len(pins),pins=pins,collisions=[],known_initial_hashes=sorted(hashes),
        scope=evidence['root_inventory']['scope'])

def build():
    evidence=common.read_json(REPORT/'FEASIBILITY_BINDINGS.json')
    if evidence['status']!='PASS_READ_ONLY_ASSET_AND_REGISTERED_ROOT_CHECK':raise ValueError('C001 bindings absent')
    registry=inventory(evidence)
    inputs=dict(evidence['input_sha256']);inputs.update(registry['pins'])
    for n in ['reports/l1_coordination_20261016/EXECUTOR_FEASIBILITY.md',
        'reports/l1_coordination_20261016/FEASIBILITY_BINDINGS.json',
        'plans/20260922_long_term_generalization/coordination/C001_DECISION_v1.md',
        'plans/20260922_long_term_generalization/coordination/C002_IMPLEMENTATION_v1.md']:
        inputs[n]=common.sha256_file(ROOT/n)
    for n in ['plans/20260922_long_term_generalization/coordination/C003_DECISION_v1.md',
        'plans/20260922_long_term_generalization/coordination/C004_STORAGE_PREPARATION_v1.md',
        'plans/20260922_long_term_generalization/coordination/C004R_REVIEW_RESPONSE_v1.md',
        'webhelp/chatgpt_review/c004_lossless_storage_code_review_20261016_v1/response.md',
        'reports/l1_coordination_20261016/C003_STORAGE_PREFLIGHT.json',LEGACY_PREPARED.relative_to(ROOT).as_posix(),
        BASE_PREPARED.relative_to(ROOT).as_posix()]:
        inputs[n]=common.sha256_file(ROOT/n)
    prior=common.read_json(ROOT/'plans/20261016_action_segment_probe/CONTRACT_FROZEN_V2.json')
    encoder=common.read_json(ROOT/'plans/20261016_partial_recovery_eval/CONTRACT_FROZEN.json')
    names={Path(n).as_posix() for n in prior['sources']}
    names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py'))
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('test_multiroot_correction*.py'))
    names.add('operations/multiroot_correction/entry.ps1')
    names.add('scripts/run.ps1')
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    historical=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    from spatial.expert import expert_config
    c=dict(schema='multiroot-corrective-calibration-v1',status='PREPARED_NOT_EXECUTION_ENABLED',execution_enabled=False,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',execution_decision=None,
        run=RUN.relative_to(ROOT).as_posix(),models=list(MODELS),optimization_seeds=[6101,6102],
        training_root_ids={str(k):v for k,v in TRAIN_IDS.items()},development_probe_ids=DEV_IDS,
        source_cut=72,source_lookahead=6,source_limit=78,expert_attempts_per_source_seed=6,
        source_initial_rule='Healthy cameras; not initially joint-successful; exclude known or repeated initial physical hashes. No near-goal/stagnation or future-outcome filter.',
        development_initial_rule='Original model-blind nontrivial home rule: distance>15mm AND yaw>5deg AND no sampled named-body contact; exclude known/source/pool duplicate initial hashes.',
        minimum_corrective_roots=6,minimum_corrective_actions=6,expert_live_controls_per_root=240,
        expert_trial_controls_per_root=20006,expert_sweeps_per_root=10,expert_seconds_per_root=450,
        original_horizon=1000,success_distance=.015,success_yaw=5.,substeps_per_control=50,
        phase_seconds=PHASE_SECONDS,seconds_cap=sum(PHASE_SECONDS.values()),caps=CAPS,phase_caps=PHASE_CAPS,
        initial=evidence['initial'],historical_training=historical,ordinary_replay=evidence['dense_replay'],
        original_supervision=evidence['original_supervision'],retention=evidence['retention_native_packet'],
        retention_state=deepcopy(historical['states'][2]),retention_requires_candidate_success=True,
        known_initial_hashes=registry['known_initial_hashes'],root_inventory=registry,
        expert=expert_config(),parity_atol=1e-10,truth_atol=1e-8,camera_health=historical['camera_health'],
        updates_per_model=200,initial_optimizer_steps=3600,final_optimizer_steps=3800,
        original_contexts=384,supplementary_contexts=96,checkpoint_every=25,optimizer_attempts_per_model=225,
        baseline_minimum_successes=4,development_count=20,net_gain_screen=2,bootstrap_seed=7301,
        inputs=inputs,sources={n:common.sha256_file(ROOT/n) for n in sorted(names)},native_resources=prior['native_resources'],
        teacher_resources=encoder['teacher_resources'],
        scope='Utility of added multi-root student-visitation corrective data versus old replay at matched training exposure. Home development only; not equal acquisition cost, spatial generalization, independent confirmation or novelty.',
        dataset_admitted=False,automatic_confirmation=False,automatic_publication=False)
    from . import codec,storage
    import numpy as np
    source=ROOT/c['retention']['.npz']['path']
    with np.load(source,allow_pickle=False) as a:anchor=a['native_data_bytes'].tobytes()
    c.update(preparation_version='V3',parent_prepared_digest=common.read_json(BASE_PREPARED)['digest'],
        storage=dict(codec=codec.VERSION,max_native_bytes=codec.MAX_NATIVE,anchor_policy='One run-local copy of the explicitly bound retention870 native bytes; direct deltas only, no chains or rotation.',
            anchor_source_npz=source.relative_to(ROOT).as_posix(),anchor_source_npz_sha256=common.sha256_file(source),
            anchor_native_sha256=hashlib.sha256(anchor).hexdigest(),anchor_length=len(anchor),
            free_floor_bytes=512*1024*1024,safe_unit_write_bytes=256*1024*1024,
            planning_delta_bytes=128*1024,planning_full_native_bytes=8*1024*1024,
            planning_checkpoint_bytes=8*1024*1024,buffer_bound_is_not_future_compression_guarantee=True))
    c['storage_planning']=storage.estimate(c)
    old=common.read_json(BASE_PREPARED)
    changed={k for k in set(old)|set(c) if old.get(k)!=c.get(k)}
    if changed-{'digest','sources','inputs','storage','storage_planning','preparation_version','parent_prepared_digest'}:
        raise ValueError('scientific field drift during V3 preparation: '+repr(changed))
    c['digest']=digest(c);validate(c);return c

def validate(c,execution=False):
    if c.get('digest')!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest mismatch')
    fixed=dict(schema='multiroot-corrective-calibration-v1',run=RUN.relative_to(ROOT).as_posix(),caps=CAPS,
        phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,seconds_cap=15000,source_cut=72,source_limit=78,
        source_lookahead=6,updates_per_model=200,original_horizon=1000,development_count=20,
        expert_live_controls_per_root=240,expert_trial_controls_per_root=20006,expert_sweeps_per_root=10,
        expert_seconds_per_root=450,initial_optimizer_steps=3600,final_optimizer_steps=3800,
        original_contexts=384,supplementary_contexts=96,minimum_corrective_roots=6,
        models=list(MODELS),optimization_seeds=[6101,6102],expert_attempts_per_source_seed=6,
        minimum_corrective_actions=6,success_distance=.015,success_yaw=5.,substeps_per_control=50,
        checkpoint_every=25,optimizer_attempts_per_model=225,baseline_minimum_successes=4,net_gain_screen=2,
        bootstrap_seed=7301,retention_requires_candidate_success=True,dataset_admitted=False,
        automatic_confirmation=False,automatic_publication=False,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
    if any(c.get(k)!=v for k,v in fixed.items()):raise ValueError('fixed C002 scope changed')
    if c.get('training_root_ids')!={str(k):v for k,v in TRAIN_IDS.items()} or c.get('development_probe_ids')!=DEV_IDS:
        raise ValueError('root sequences changed')
    from . import codec,storage
    codec._spec(c)
    if c.get('preparation_version')!='V3' or c['storage_planning']!=storage.estimate(c):raise ValueError('storage preparation changed')
    if c['storage']['free_floor_bytes']!=512*1024*1024 or c['storage']['safe_unit_write_bytes']!=256*1024*1024:
        raise ValueError('disk safety reserve changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('bound file changed: '+n)
    if execution:
        if c.get('status')!='FROZEN_EXECUTION_ENABLED' or not c.get('execution_enabled') or not c.get('execution_decision'):
            raise ValueError('C002 is preparation only; later bounded execution decision absent')
        d=c['execution_decision']
        if common.sha256_file(ROOT/d['path'])!=d['sha256']:raise ValueError('execution decision identity changed')
    return c

def freeze(decision):
    """Called only after the actual next coordination run package is received."""
    if FROZEN.exists():raise ValueError('frozen execution identity retained')
    path=Path(decision).resolve();path.relative_to(ROOT/'plans/20260922_long_term_generalization/coordination')
    if not path.is_file() or not path.name.startswith('C005'):raise ValueError('expected later C005 run package for V3')
    c=validate(common.read_json(PREPARED));c=deepcopy(c)
    c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True,
        execution_decision=dict(path=path.relative_to(ROOT).as_posix(),sha256=common.sha256_file(path)))
    c['digest']=digest({k:v for k,v in c.items() if k!='digest'});validate(c,execution=True)
    common.write_json(FROZEN,c);return c

def load(execution=False):
    if execution and not FROZEN.exists():raise ValueError('V3 preparation only; actual C005 frozen execution identity absent')
    return validate(common.read_json(FROZEN if execution else PREPARED),execution)
