"""L1 visual-shift pilot v2 — same frozen experiment, one pre-registered change: the checkpoint rule.

v1 froze "6 models trained 5000 updates, evaluate step_005000" and its partial results (recorded in
reports/l1_visual_shift/OBSERVATIONS.md) show that final-step checkpoints on this data are
degenerate: 0/100 home where the same data at N9's registered 1000-step scored 15-18/100 and
historical validation-best models scored 32-35/100. v2 keeps every other frozen field (data, arms,
recipe, augmentation operator, seeds discipline, windows, screens, budget formula) and changes only
the checkpoint selection rule, pre-registered here before any v2 training.

Deliberately implemented as NEW files: the v1 digest-bound source set stays byte-identical while
v1's evaluation may still be writing cells.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift as vs  # noqa: E402
from research.generalization.contracts import digest, read_json  # noqa: E402

SCHEMA = 'l1-visual-shift-executable-v2'
FINAL_STEP = 5000
MODEL_COUNT = 6
CELL_COUNT = 30
EPISODES = 3000
CONDITIONS = vs.EVALUATION_CONDITIONS
CHECKPOINT_RULES = ('validation_best_five_cell_5ep', 'fixed_step_001000')
NINE_RUN = 'runs/n9_spatial_response_5703c375964a'
BUNDLE = 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_config(path):
    cfg = read_json(Path(path))
    if cfg.get('schema') != SCHEMA:
        raise ValueError(f'only an executable {SCHEMA} configuration is accepted here')
    if cfg.get('status') != 'EXECUTABLE_BOUND_NO_LAUNCH':
        raise ValueError('the v2 config must remain a no-launch executable contract')
    if cfg.get('execution_enabled') is not False:
        raise ValueError('this module never enables execution')
    return validate(cfg)


def validate(cfg):
    problems = []
    if cfg.get('protocol') != 'l1-visual-shift-pilot-v2':
        problems.append('protocol differs from the v2 transform protocol')
    if cfg.get('parent_protocol') != 'l1-visual-shift-pilot-v1':
        problems.append('v2 must name its parent protocol')
    provenance = cfg.get('provenance') or {}
    if not provenance.get('v1_observation') or not Path(ROOT / provenance['v1_observation']).is_file():
        problems.append('v2 must cite the v1 observation record that motivated the change')
    data = cfg.get('data') or {}
    if data.get('training_ids_source') != NINE_RUN + '/TRAINING_SUPPORT_AUDIT.json':
        problems.append('training IDs must come from the frozen N9 support audit')
    if data.get('bundle') != BUNDLE:
        problems.append('the bundle must be the N9-support bundle')
    ids = data.get('training_ids')
    if not isinstance(ids, list) or len(ids) != 24 or len(set(ids)) != 24:
        problems.append('exactly 24 unique frozen training IDs are required')
    rule = cfg.get('checkpoint_rule') or {}
    if rule.get('id') not in CHECKPOINT_RULES:
        problems.append(f'checkpoint_rule.id must be one of {CHECKPOINT_RULES}')
    if rule.get('registered_before_training') is not True:
        problems.append('the checkpoint rule must be marked registered before training')
    if rule.get('matched_across_arms') is not True:
        problems.append('the checkpoint rule must be identical across arms')
    if not any('outcome' in entry for entry in rule.get('forbidden') or []):
        problems.append('the forbidden list must explicitly exclude outcome-driven selection')
    recipe = cfg.get('training') or {}
    for key, value in (('updates', FINAL_STEP), ('microbatch', 4), ('accumulate', 4),
                       ('lr', 1e-4), ('weight_decay', 1e-6), ('clip', 10), ('warmup', 500),
                       ('schedule_denominator', FINAL_STEP), ('checkpoint_every', 1000),
                       ('precision', 'float32')):
        if recipe.get(key) != value:
            problems.append(f'training.{key} must be {value}, got {recipe.get(key)!r}')
    if recipe.get('n_action_steps') != 6 or recipe.get('mode', 'act_a0') != cfg.get('act_mode', 'act_a0'):
        problems.append('ACT A0 with six executed action steps')
    if cfg.get('arms') != ['C', 'T']:
        problems.append('the two arms must be exactly C and T')
    seeds = cfg.get('optimizer_seeds')
    if not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3:
        problems.append('exactly three distinct optimizer seeds are required')
    windows = cfg.get('evaluation_windows')
    if not isinstance(windows, list) or len(windows) != 3:
        problems.append('exactly three evaluation windows are required')
    spans = []
    for window in windows:
        if window.get('seed_pair') not in (1, 2, 3) or window.get('count') != 100:
            problems.append('each window must hold 100 resets for a named seed pair')
        spans.append(set(range(window.get('seed_base', 0), window.get('seed_base', 0)
                               + window.get('count', 0))))
    if len(spans) == 3 and (spans[0] & spans[1] or spans[0] & spans[2] or spans[1] & spans[2]):
        problems.append('evaluation windows must be disjoint')
    if any(seed in {'4401', 4401, '4402', 4402, '4403', 4403} or seed in {4401, 4402, 4403}
           for seed in seeds):
        problems.append('v2 must not reuse v1 optimizer seeds')
    for window in windows:
        for used in (150000, 150100, 150200):
            span = set(range(window.get('seed_base', 0), window.get('seed_base', 0) + 100))
            if used in span:
                problems.append(f'v2 window {window["seed_base"]} overlaps the v1 window at {used}')
    screen = cfg.get('screen') or {}
    if (screen.get('mean_shifted_gain_min'), screen.get('positive_pairs_min'),
            screen.get('mean_home_gain_min'), screen.get('all_complete_required')) != (0.05, 2, 0.0, True):
        problems.append('the frozen screens are unchanged from v1')
    evaluation = cfg.get('evaluation') or {}
    if evaluation.get('conditions') != list(CONDITIONS):
        problems.append(f'evaluation conditions must be {list(CONDITIONS)}')
    if evaluation.get('cells') != CELL_COUNT or evaluation.get('episodes') != EPISODES:
        problems.append('30 cells and 3000 episodes are the fixed matrix')
    if problems:
        raise ValueError('v2 configuration is not the frozen design: ' + '; '.join(problems))
    return cfg


def protocol_digest(cfg):
    return digest({'salt': 'l1-visual-shift-pilot-v2', 'config': cfg,
                   'sources': source_hashes(cfg)})


def source_hashes(cfg):
    root = ROOT
    names = ['research/generalization/visual_shift.py',
             'research/generalization/visual_shift_v2.py',
             'src/spatial/student_train.py', 'src/spatial/student_data.py',
             'src/spatial/student_eval.py', 'src/spatial/backend.py',
             'scripts/l1_visual_shift_v2_train.py', 'scripts/l1_visual_shift_v2_eval.py',
             'scripts/l1_visual_shift_v2_analysis.py']
    return {name: sha(root / name) for name in names if (root / name).is_file()}


# --- checkpoint rule -----------------------------------------------------------------------------
def resolve_checkpoint(cfg, run_path):
    """Resolve each arm/seed job's evaluation checkpoint from the registered rule.

    Reads only the run's own receipts (checkpoint.json validation_l1 values). Outcome (closed-loop
    success) never enters the choice. The rule is identical for C and T.
    """
    run = Path(run_path)
    rule = cfg['checkpoint_rule']['id']
    resolved = {}
    for arm in cfg['arms']:
        for seed in cfg['optimizer_seeds']:
            job = run / f'train_{arm.lower()}_seed{seed}'
            checkpoints = job / 'checkpoints'
            if not checkpoints.is_dir():
                raise ValueError(f'training run {job} has no checkpoints yet')
            best = None
            for path in sorted(checkpoints.glob('step_*/checkpoint.json')):
                receipt = read_json(path)
                value = receipt.get('validation_l1')
                if value is None:
                    continue
                step = int(path.parent.name.replace('step_', ''))
                if step == 0:
                    continue  # an untrained checkpoint is not a candidate
                if best is None or value < best[0] - 1e-12:
                    best = (value, step, path.parent)
            if best is None:
                raise ValueError(f'no milestone validation receipt in {checkpoints}')
            if rule == 'fixed_step_001000':
                step_dir = checkpoints / 'step_001000'
                if not step_dir.is_dir():
                    raise ValueError('fixed_step_001000 requires the step_001000 checkpoint')
                chosen = ('fixed_step_001000', 1000, step_dir)
            else:
                chosen = (rule, best[1], best[2])
            resolved[f'{arm}/{seed}'] = {'rule': chosen[0], 'step': chosen[1],
                                         'checkpoint': str(chosen[2].relative_to(ROOT)),
                                         'validation_l1': best[0] if rule != 'fixed_step_001000' else None,
                                         'arm': arm, 'optimizer_seed': seed}
    if len({value['rule'] for value in resolved.values()}) != 1:
        raise ValueError('the checkpoint rule must be identical across arms')
    return resolved


# --- matrix ---------------------------------------------------------------------------------------
def training_jobs(cfg):
    jobs = []
    digest12 = protocol_digest(cfg)[:12]
    root = f"runs/l1_visual_shift_{digest12}"
    for pair in cfg['optimizer_seeds']:
        for arm in cfg['arms']:
            jobs.append({'id': digest(['l1-visual-shift-v2', 'train', arm, pair])[:20],
                         'kind': 'train', 'arm': arm, 'optimizer_seed': pair,
                         'updates': FINAL_STEP,
                         'run': f'{root}/train_{arm.lower()}_seed{pair}'})
    if len({job['id'] for job in jobs}) != MODEL_COUNT:
        raise ValueError('duplicate training job identity')
    return jobs


def evaluation_cells(cfg, jobs=None, checkpoints=None):
    """30 cells; checkpoints is the resolved rule map (post-training)."""
    jobs = training_jobs(cfg) if jobs is None else jobs
    windows = {w['seed_pair']: w for w in cfg['evaluation_windows']}
    pair_number = {seed: index + 1 for index, seed in enumerate(sorted(cfg['optimizer_seeds']))}
    cells = []
    for job in jobs:
        pair = pair_number[job['optimizer_seed']]
        window = windows[pair]
        for condition in CONDITIONS:
            cell = {'id': digest(['l1-visual-shift-v2', 'eval', job['id'], condition])[:20],
                    'kind': 'eval', 'arm': job['arm'], 'model_id': job['id'],
                    'optimizer_seed': job['optimizer_seed'], 'seed_pair': pair,
                    'condition': condition, 'seed_base': window['seed_base'],
                    'count': window['count'], 'max_steps': cfg['evaluation']['max_steps']}
            if checkpoints is not None:
                resolved = checkpoints[f"{job['arm']}/{job['optimizer_seed']}"]
                cell['checkpoint'] = resolved['checkpoint']
                cell['checkpoint_rule'] = resolved['rule']
                cell['checkpoint_step'] = resolved['step']
            cell['run'] = (f"runs/l1_visual_shift_{protocol_digest(cfg)[:12]}/"
                           f"eval_{job['arm'].lower()}_seed{job['optimizer_seed']}_{condition}")
            cells.append(cell)
    if len({cell['id'] for cell in cells}) != CELL_COUNT:
        raise ValueError('duplicate evaluation cell identity')
    return cells


def prepare(run_root, cfg):
    """Freeze the v2 matrix. Training checkpoints resolve after training, before evaluation."""
    run_root = Path(run_root)
    digest12 = protocol_digest(cfg)[:12]
    if run_root.name != f'l1_visual_shift_{digest12}':
        raise ValueError('the run directory must be named after the protocol digest')
    jobs = training_jobs(cfg)
    cells = evaluation_cells(cfg, jobs)
    freeze = run_root / 'FREEZE.json'
    if freeze.exists():
        return read_json(freeze)
    (run_root / 'manifests').mkdir(parents=True, exist_ok=True)
    for name, value in (('TRAINING_JOBS.json', jobs), ('EVALUATION_CELLS.json', cells),
                        ('CHECKPOINT_RULE.json', cfg['checkpoint_rule'])):
        path = run_root / 'manifests' / name
        path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    summary = {'schema': 'l1-visual-shift-freeze-summary-v2', 'run': str(run_root),
               'protocol_digest': protocol_digest(cfg), 'digest12': digest12,
               'parent_protocol': cfg['parent_protocol'],
               'checkpoint_rule': cfg['checkpoint_rule']['id'],
               'training_jobs': len(jobs), 'evaluation_cells': len(cells),
               'models': MODEL_COUNT, 'episodes': EPISODES,
               'execution_enabled': False,
               'authorization_required': 'a new user launch instruction for v2; v1 authorization '
                                         'does not carry over'}
    freeze.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def require_launch_authorization(action):
    """v2 has its own authorization record; the v1 file does not transfer."""
    marker = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json'
    if not marker.is_file():
        raise PermissionError(
            f'launch authorization is required to {action}; the v1 authorization does not carry '
            f'over to v2. Record {marker.name} only after the user explicitly authorizes v2.')
    record = read_json(marker)
    if record.get('execution_enabled') is not True or not record.get('authorized_by_user'):
        raise PermissionError(f'v2 authorization does not enable execution: {marker.name}')
    return record


def status(run_root, cfg):
    import json
    run_root = Path(run_root)
    jobs = read_json(run_root / 'manifests' / 'TRAINING_JOBS.json')
    cells = read_json(run_root / 'manifests' / 'EVALUATION_CELLS.json')

    def safe(path):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except Exception:
            return {}

    training = []
    for job in jobs:
        run = ROOT / job['run']
        terminal = safe(run / 'terminal.json')
        heartbeat = safe(run / 'heartbeat.json')
        training.append({'id': job['id'], 'arm': job['arm'],
                         'optimizer_seed': job['optimizer_seed'],
                         'status': terminal.get('status') or heartbeat.get('status') or 'NOT_STARTED',
                         'updates': heartbeat.get('updates', terminal.get('updates', 0))})
    evaluation = []
    for cell in cells:
        gate = safe(ROOT / cell['run'] / 'gate.json')
        evaluation.append({'id': cell['id'], 'arm': cell['arm'], 'condition': cell['condition'],
                           'status': gate.get('verdict') or 'NOT_STARTED',
                           'valid': gate.get('valid'), 'successes': gate.get('successes')})
    checkpoints = None
    if (run_root / 'manifests' / 'CHECKPOINT_RESOLUTION.json').is_file():
        checkpoints = read_json(run_root / 'manifests' / 'CHECKPOINT_RESOLUTION.json')
    return {'schema': 'l1-visual-shift-status-v2', 'run': str(run_root),
            'protocol_digest': protocol_digest(cfg),
            'training_models_complete': sum(1 for row in training if row['status'] == 'COMPLETE'),
            'models_expected': MODEL_COUNT,
            'evaluation_cells_pass': sum(1 for row in evaluation if row['status'] == 'PASS'),
            'cells_expected': CELL_COUNT,
            'training': training, 'evaluation': evaluation, 'checkpoints': checkpoints}
