"""One recipe and verified input identity for the 2026-10-08 paper plan."""
from pathlib import Path
import json
import hashlib
import re

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/20261008_p1_closeout'
RUN = ROOT / 'runs/p1_closeout_20261008'
PAPER = ROOT / 'papers/20261008_task_representation'
FTE_RUNS = [ROOT / 'runs/fte_bridge_20261007', ROOT / 'runs/fte_bridge_seed6102_20261008']
SCREEN = ROOT / 'runs/fte_recovery_validation_20261008/screen/RESETS_MATERIALIZED.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def recipe():
    return {'schema': 'p1-closeout-recipe-v1', 'execution_enabled_by_preparation': False,
        'source_plan': 'webhelp/NEXT_RESEARCH_AND_PAPER_PLAN_20261008.md',
        'train_seeds': [6101, 6102], 'arms': ['imagenet_frozen', 'imagenet_finetuned'],
        'train': {'updates': 3000, 'effective_batch': 64, 'microbatch': 8,
                  'head_lr': 0.0003, 'backbone_lr': 0.00001, 'weight_decay': 0.,
                  'beta': 0.02, 'precision': 'float32', 'checkpoint_every': 100,
                  'checkpoint_retention': 'current, previous, and steps 1000/2000/3000',
                  'selection': 'fixed endpoint only', 'bn': 'eval statistics; affine trainable only in finetuned arm'},
        'model': {'architecture': 'shared ResNet18 GAP; concatenate camera/frame features and two joint states',
                  'head_hidden': 256, 'head_layers': 2, 'head_norm': 'LayerNorm',
                  'activation': 'GELU', 'horizon': 6, 'image_size': 224,
                  'preprocess': 'RGB uint8/255, bilinear resize224, ImageNet mean/std'},
        'evaluation': {'base_seed': 20271001, 'probe_span': 500, 'count': 100,
                       'steps': 1000, 'teacher_count': 100, 'total_episodes': 800,
                       'success_dxy_m': .015, 'success_yaw_deg': 5.,
                       'execution': '6 absolute XY targets then fresh two-frame observation'},
        'cost': {'warmup': 10, 'repeats': 100, 'precision': 'float32',
                 'scope': 'raw two-frame two-camera observations -> physical six-action CPU array; synchronized'},
        'caps_hours': {'prepare_runtime': .5, 'train_per_arm_seed': 4.,
                       'hold_diagnostic': 2., 'eval_per_model': 2., 'eval_teacher': 8., 'cost_per_model': .5},
        'long_term': {'separate_from_p1': True, 'train_updates': 3000,
                      'mixture_components': 4, 'seeds': [6101, 6102],
                      'generative_eval_base': 20271501, 'generative_eval_count': 20,
                      'weighted_eval_base': 20273001, 'weighted_eval_count': 20,
                      'second_task_base': 887701, 'second_task_count': 20,
                      'head_train_cap_hours': 2., 'development_eval_cap_hours': 4.,
                      'second_task_cap_hours': 2., 'sensitive_coordinate_weight': 2.,
                      'perturb_rms_mm': 2., 'perturb_structures': ['iid', 'x', 'y', 'persistent'],
                      'mechanism_base': 20272001, 'mechanism_count': 20,
                      'second_task': 'CubePlace; native four-dimensional action semantics',
                      'method_training_requires_mechanism_evidence': True},
        'claims': {'recipe_comparison_not_single_factor': True,
                   'teacher_prior_cost_is_not_zero': True,
                   'technical_missing_is_not_policy_failure': True,
                   'two_training_seeds_not_200_independent_models': True}}


def source_identity():
    from research.skill_recovery import common
    files = sorted((ROOT / 'research/p1_closeout').glob('*.py'))
    files += sorted((ROOT / 'research/skill_recovery').glob('*.py'))
    files += [ROOT / 'research/fte_followup/recovery_validation.py', ROOT / 'src/spatial/backend.py',
              ROOT / 'scripts/run.ps1', ROOT / 'scripts/fte_detach.ps1', ROOT / 'scripts/fte_detached_worker.ps1']
    files += [ROOT / 'src/spatial/core.py', ROOT / 'src/spatial/runtime.py']
    files += [ROOT / 'research/deployment_efficiency' / name for name in
              ('execution.py', 'g05_teacher_cache.py', 'g05_probe.py', 'g05_train.py')]
    return {str(p.relative_to(ROOT)): common.sha256_file(p) for p in files}


def seed_audit(base, span, *, ignore_paths=()):
    """Inspect seed fields in registered metadata and CSV; never infer use from a float substring."""
    import subprocess
    from research.skill_recovery import common
    prefixes = {str(base)[:-3], str(base + span)[:-3]}
    pattern = r'\b(?:' + '|'.join(sorted(prefixes)) + r')\d{3}\b'
    cmd = ['rg', '-l', pattern, 'runs', 'plans', 'configs', 'reports', 'research',
           '--glob', '*.json', '--glob', '*.csv', '--glob', '!units/**']
    found = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if found.returncode not in (0, 1):
        raise RuntimeError('seed audit search failed: ' + found.stderr)
    conflicts = []
    for name in found.stdout.splitlines():
        path = ROOT / name
        if path.is_relative_to(PLAN) or path.is_relative_to(RUN) or any(path.is_relative_to(Path(p)) for p in ignore_paths):
            continue
        if path.suffix == '.csv':
            import csv
            with path.open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f):
                    for key, val in row.items():
                        if key and 'seed' in key.lower() and val and re.fullmatch(r'\d+', val):
                            if base <= int(val) < base + span:
                                conflicts.append({'path': name, 'field': key, 'seed': int(val)})
        else:
            def visit(value, key=''):
                if isinstance(value, dict):
                    for k, v in value.items(): visit(v, k)
                elif isinstance(value, list):
                    for v in value: visit(v, key)
                elif ('seed' in key.lower() or key in ('base', 'reset', 'reset_base')) and isinstance(value, int):
                    if base <= value < base + span:
                        conflicts.append({'path': name, 'field': key, 'seed': value})
            visit(read(path))
    if conflicts:
        raise ValueError(f'proposed reset interval overlaps registered seeds: {conflicts[:5]}')
    return {'base': base, 'span': span, 'conflicts': conflicts,
            'scope': 'seed/base fields in project JSON and CSV at preparation time; rechecked at launch',
            'checked_utc': common.now_utc()}


def prepare():
    from research.skill_recovery import common, teacher_feature_bridge as bridge
    from spatial.core import source_files
    from research.deployment_efficiency.g05_probe import backbone_path
    PLAN.mkdir(parents=True, exist_ok=True)
    cfg = recipe()
    inputs = {}
    def pin(path):
        path = Path(path).resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        inputs[str(path)] = common.sha256_file(path)
    pin(ROOT / cfg['source_plan'])
    for run in FTE_RUNS:
        for name in ('BRIDGE_CONFIG.json', 'FTE_SPLIT.json', 'ACTION_STATS.json'):
            pin(run / name)
        pin(bridge.selected_head_checkpoint(run))
    pin(FTE_RUNS[0] / 'FEATURES_MANIFEST.json')
    for entry in read(FTE_RUNS[0] / 'FEATURES_MANIFEST.json')['episodes'].values():
        if entry.get('file'): pin(FTE_RUNS[0] / entry['file'])
    split = read(FTE_RUNS[0] / 'FTE_SPLIT.json')
    if len(split['train']) != 24 or len(split['validation']) != 4:
        raise ValueError('P1 requires the original 24/4 split')
    if read(FTE_RUNS[1] / 'FTE_SPLIT.json') != split:
        raise ValueError('FTE seed split mismatch')
    receipt = read(FTE_RUNS[0] / 'BRIDGE_CONFIG.json')['source']['receipt']
    pin(receipt)
    for entry in split['train'] + split['validation']:
        bridge.load_episode_arrays(receipt, entry)
        for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
            pin(bridge.material_folder(receipt, entry['episode_id']) / (name + '.npy'))
    pin(SCREEN)
    pin(bridge.PROTOCOL_PATH)
    pin(backbone_path())
    paths = source_files()
    pin(paths['env_source'] / 'env_gym_ee.py'); pin(paths['xml'])
    teacher = read(bridge.PROTOCOL_PATH)['teacher']
    for name in teacher['files']: pin(Path(teacher['weights_path']) / name)
    for folder in ('src/manipulation_lab', 'assets/so100'):
        for path in sorted((ROOT / 'extensions/manipulation_lab' / folder).rglob('*')):
            if path.is_file() and (path.suffix in ('.py', '.xml', '.stl', '.STL', '.obj')): pin(path)
    cfg['inputs'] = inputs
    cfg['fte_checkpoints'] = [str(bridge.selected_head_checkpoint(r)) for r in FTE_RUNS]
    cfg['receipt'] = str(receipt)
    cfg['backbone_path'] = str(backbone_path())
    cfg['teacher_prior'] = {'source': teacher['weights_path'],
                            'training_data_and_original_training_cost': 'not fully verified; not zero'}
    cfg['seed_audit'] = seed_audit(cfg['evaluation']['base_seed'], cfg['evaluation']['probe_span'])
    cfg['long_term_seed_audits'] = [seed_audit(base,500) for base in (20271501,20272001,20273001,887701)]
    cfg['digest'] = digest({k: v for k, v in cfg.items() if k not in ('digest', 'seed_audit', 'long_term_seed_audits')})
    target = PLAN / 'CONTRACT.json'
    if target.exists() and read(target)['digest'] != cfg['digest'] and (RUN / 'PIPELINE_STATE.json').exists():
        raise ValueError('prepared contract drift; use a new plan version')
    common.write_json(target, cfg)
    return cfg


def runtime_revisions(run, cfg, original):
    """Accept verified operational repairs without replacing the frozen source map."""
    from research.skill_recovery import common
    accepted = original
    scoped = False
    for path in sorted((Path(run) / 'p1_runtime_revisions').glob('*.json')):
        revision = read(path)
        if (revision['old_sources'] != accepted or revision['original_sources'] != original or
                revision['contract_digest'] != cfg['digest'] or not revision['user_authorization'] or
                revision['scientific_contract_changed'] or revision['budget_changed']):
            raise ValueError('invalid P1 operational revision chain')
        verification = Path(revision['verification_file'])
        if common.sha256_file(verification) != revision['verification_sha256'] or read(verification)['status'] != 'PASS':
            raise ValueError('P1 repair verification drift')
        accepted = revision['new_sources']
        scoped = scoped or revision.get('p1_only_dependency_scope', False)
    return accepted, scoped


def validate(cfg, *, sources=None, run=None):
    from research.skill_recovery import common
    if digest({k: v for k, v in cfg.items() if k not in ('digest', 'seed_audit', 'long_term_seed_audits')}) != cfg['digest']:
        raise ValueError('P1 contract digest drift')
    scoped = False
    accepted = sources
    if run is not None and (Path(run) / 'PIPELINE_STATE.json').exists():
        state = read(Path(run) / 'PIPELINE_STATE.json')
        if state['contract_digest'] != cfg['digest']:
            raise ValueError('run and contract identity differ')
        if sources is not None and sources != state['sources']:
            raise ValueError('caller source map differs from frozen run')
        accepted, scope_repair = runtime_revisions(run, cfg, state['sources'])
        scoped = scope_repair and state['include_long_term'] is False
    cube_root = ROOT / 'extensions/manipulation_lab'
    for path, expected in cfg['inputs'].items():
        # P1-only never imports or executes CubePlace; full-plan runs retain every pin.
        if scoped and Path(path).resolve().is_relative_to(cube_root):
            continue
        if common.sha256_file(path) != expected:
            raise ValueError('P1 input drift: ' + path)
    if accepted is not None and source_identity() != accepted:
        raise ValueError('P1 runtime source drift; retain run and prepare explicit repair')


def append_scope_repair(run, *, user_authorization, verification_file):
    """A narrow migration for P1-only dependency admission; no scientific input is repinned."""
    from research.skill_recovery import common
    run = Path(run).resolve();run.relative_to(ROOT)
    state = read(run / 'PIPELINE_STATE.json')
    if state['include_long_term'] is not False or not user_authorization:
        raise ValueError('scope repair requires the existing P1-only authorization')
    if common.owner_alive(run) or any(common.owner_alive(r['run']) for r in state['stages'].values()):
        raise ValueError('cannot repair an active P1 worker')
    cfg = read(PLAN / 'CONTRACT.json')
    accepted, _ = runtime_revisions(run, cfg, state['sources'])
    current = source_identity()
    changed = [p for p in sorted(set(accepted) | set(current)) if accepted.get(p) != current.get(p)]
    allowed = {str(Path('research/p1_closeout') / name) for name in ('contract.py', 'pipeline.py')}
    if not changed or not set(changed) <= allowed:
        raise ValueError('repair contains source changes outside dependency admission and orchestration')
    cube = ROOT / 'extensions/manipulation_lab'
    ignored = {p: h for p, h in cfg['inputs'].items() if Path(p).resolve().is_relative_to(cube)}
    for path, expected in cfg['inputs'].items():
        if path not in ignored and common.sha256_file(path) != expected:
            raise ValueError('relevant scientific input drift: ' + path)
    verification_file = Path(verification_file).resolve()
    if read(verification_file)['status'] != 'PASS':raise ValueError('repair tests not passed')
    revisions = sorted((run / 'p1_runtime_revisions').glob('*.json'))
    target = run / 'p1_runtime_revisions' / f'{len(revisions)+1:03d}.json'
    if target.exists():raise FileExistsError(target)
    common.write_json(target, {'schema':'p1-operational-revision-v1', 'original_sources':state['sources'],
        'old_sources':accepted, 'new_sources':current, 'changed_paths':changed,
        'contract_digest':cfg['digest'], 'frozen_contract_file_sha256':common.sha256_file(PLAN/'CONTRACT.json'),
        'p1_only_dependency_scope':True, 'unused_cubeplace_original_pins':ignored,
        'reason':'P1-only run incorrectly depended on unrelated concurrent CubePlace development',
        'user_authorization':user_authorization, 'verification_file':str(verification_file),
        'verification_sha256':common.sha256_file(verification_file), 'created_utc':common.now_utc(),
        'scientific_contract_changed':False, 'budget_changed':False})
    return target
