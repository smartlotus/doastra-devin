"""L1 visual-shift pilot: freeze, dispatch, budget and report binding.

Nothing in this module trains, renders or rolls out a policy. It binds the frozen protocol to
concrete job identities, refuses duplicate or incomplete matrices, enforces the campaign budget
arithmetic and names the receipts the final package must contain. Execution lives in
scripts/l1_visual_shift_*.py and always requires an explicit user launch instruction.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift as vs  # noqa: E402
from research.generalization.contracts import digest, read_json  # noqa: E402

SCHEMA = 'l1-visual-shift-executable-v1'
PROTOCOL_DIGEST_SALT = 'l1-visual-shift-pilot-v1'
N9_RUN = 'runs/n9_spatial_response_5703c375964a'
BUNDLE_PATH = 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
FINAL_STEP = 5000
CELL_COUNT = 30
MODEL_COUNT = 6
EPISODES = 3000
CONDITIONS = vs.EVALUATION_CONDITIONS


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


LAUNCH_MARKER = 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION.json'


def require_launch_authorization(action):
    """The single execution gate. No plan, config or receipt substitutes for the user's instruction.

    A launch instruction is recorded as an explicit authorization file naming the authorized
    action, the protocol digest and the campaign cap. Its absence is a hard stop, so a training or
    evaluation job can never be started merely because this pilot exists.
    """
    marker = ROOT / LAUNCH_MARKER
    if not marker.is_file():
        raise PermissionError(
            f'launch authorization is required to {action}; a plan, config or manifest is not an '
            f'instruction. Record {LAUNCH_MARKER} only after the user explicitly authorizes it.')
    record = read_json(marker)
    if record.get('execution_enabled') is not True:
        raise PermissionError(f'{LAUNCH_MARKER} does not enable execution')
    if not record.get('authorized_by_user'):
        raise PermissionError(f'{LAUNCH_MARKER} does not name a user authorization')
    return record


def load_config(path):
    cfg = read_json(Path(path))
    if cfg.get('schema') != SCHEMA:
        raise ValueError(f'only an executable {SCHEMA} configuration is accepted here')
    if cfg.get('status') != 'EXECUTABLE_BOUND_NO_LAUNCH':
        raise ValueError('the derived config must remain a no-launch executable contract')
    if cfg.get('execution_enabled') is not False:
        raise ValueError('this module never enables execution')
    return validate(cfg)


def validate(cfg):
    problems = []
    if cfg.get('protocol') != vs.PROTOCOL:
        problems.append('protocol differs from the frozen transform protocol')
    data = cfg.get('data') or {}
    if data.get('training_ids_source') != N9_RUN + '/TRAINING_SUPPORT_AUDIT.json':
        problems.append('the training IDs must come from the frozen N9 support audit')
    if data.get('bundle') != BUNDLE_PATH:
        problems.append('the bundle must be the N9-support bundle')
    ids = data.get('training_ids')
    if not isinstance(ids, list) or len(ids) != 24 or len(set(ids)) != 24:
        problems.append('exactly 24 unique frozen training IDs are required')
    arms = cfg.get('arms')
    if arms != ['C', 'T']:
        problems.append('the two arms must be exactly C and T')
    recipe = cfg.get('training') or {}
    for key, value in (('updates', FINAL_STEP), ('microbatch', 4), ('accumulate', 4),
                       ('lr', 1e-4), ('weight_decay', 1e-6), ('clip', 10.0), ('warmup', 500),
                       ('checkpoint_every', 1000), ('precision', 'float32'),
                       ('schedule_denominator', FINAL_STEP)):
        if recipe.get(key) != value:
            problems.append(f'training.{key} must be {value}, got {recipe.get(key)!r}')
    if recipe.get('selection') != 'final_step_005000':
        problems.append('the scientific checkpoint is the final step_005000')
    seeds = cfg.get('optimizer_seeds')
    if not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3:
        problems.append('exactly three distinct optimizer seeds are required')
    windows = cfg.get('evaluation_windows')
    if not isinstance(windows, list) or len(windows) != 3:
        problems.append('exactly three evaluation windows are required')
    spans = []
    for window in windows:
        pair, base, count = window.get('seed_pair'), window.get('seed_base'), window.get('count')
        if pair not in (1, 2, 3) or count != 100:
            problems.append(f'window for seed pair {pair} must hold 100 resets')
        spans.append(set(range(base, base + count)))
    if len(spans) == 3 and (spans[0] & spans[1] or spans[0] & spans[2] or spans[1] & spans[2]):
        problems.append('evaluation windows must be disjoint')
    evaluation = cfg.get('evaluation') or {}
    if evaluation.get('conditions') != list(CONDITIONS):
        problems.append(f'evaluation conditions must be {list(CONDITIONS)}')
    if evaluation.get('count_per_cell') != 100 or evaluation.get('models') != MODEL_COUNT:
        problems.append('100 resets per cell over six models')
    if evaluation.get('cells') != CELL_COUNT or evaluation.get('episodes') != EPISODES:
        problems.append('30 cells and 3000 episodes are the fixed matrix')
    if evaluation.get('max_steps') != 1000:
        problems.append('the step limit is 1000')
    predicate = evaluation.get('success_predicate') or {}
    if (predicate.get('distance_m'), predicate.get('yaw_deg')) != (0.015, 5.0):
        problems.append('the success predicate is distance <= 0.015 m and yaw <= 5 degrees')
    if evaluation.get('minimum_valid_per_cell') != 80:
        problems.append('the completeness screen is at least 80 valid resets per cell')
    augmentation = cfg.get('augmentation') or {}
    bound = {'arm': 'T', 'training_only': True, 'probability_per_sample': 0.5,
             'shared_enable_across_cameras': True, 'pad_pixels': 8, 'padding': 'replicate',
             'offset_range_inclusive': [-8, 8], 'camera_offsets': 'independent',
             'history_offsets': 'shared_per_camera', 'crop_origin': '[pad+dy, pad+dx]',
             'output_hw': [224, 224], 'input_domain': '[0,1]_float32_CHW',
             'placement': 'after_255_chw_conversion_before_image_normalization',
             'rng_checkpointed': True, 'rng_private': True,
             'evaluation_augmentation': 'always_disabled',
             'test_time_crop_averaging': 'none'}
    for key, value in bound.items():
        if augmentation.get(key) != value:
            problems.append(f'augmentation.{key} must be {value!r}, got {augmentation.get(key)!r}')
    if augmentation.get('offsets_per_camera_when_enabled') != (2 * 8 + 1) ** 2:
        problems.append('augmentation.offsets_per_camera_when_enabled must be 289')
    if augmentation.get('action_targets') != 'unchanged_absolute_mocap_xy':
        problems.append('augmentation.action_targets must keep the absolute mocap target unchanged')
    screen = cfg.get('screen') or {}
    if (screen.get('mean_shifted_gain_min'), screen.get('positive_pairs_min'),
            screen.get('mean_home_gain_min'), screen.get('all_complete_required')) != (0.05, 2, 0.0, True):
        problems.append('the frozen spending screens are mean dG >= 0.05, at least two strictly '
                        'positive pairs, mean dH >= 0, all cells complete')
    budget = cfg.get('budget') or {}
    if budget.get('contingency_multiplier') != 1.25:
        problems.append('the contingency multiplier is 1.25')
    if budget.get('total_active_hours_cap') != 24:
        problems.append('the proposed campaign cap is 24 active GPU/render hours')
    if budget.get('authorization') is not False:
        problems.append('campaign authorization must remain false until the user grants it')
    if not cfg.get('claims', {}).get('independent_cohorts') == 0:
        problems.append('this pilot has zero independent cohorts and must say so')
    if problems:
        raise ValueError('l1 visual-shift configuration is not the frozen design: ' + '; '.join(problems))
    return cfg


def protocol_digest(cfg):
    """The digest that names the run. It binds every frozen field plus the exact source hashes."""
    return digest({'salt': PROTOCOL_DIGEST_SALT, 'config': cfg,
                   'sources': source_hashes(cfg)})


def source_hashes(cfg):
    root = ROOT
    names = ['research/generalization/visual_shift.py',
             'research/generalization/visual_shift_training.py',
             'research/generalization/visual_shift_pilot.py',
             'research/generalization/visual_shift_analysis.py',
             'src/spatial/student_train.py', 'src/spatial/student_data.py',
             'src/spatial/student_eval.py', 'src/spatial/backend.py',
             'scripts/l1_visual_shift_train.py', 'scripts/l1_visual_shift_eval.py',
             'scripts/l1_visual_shift_analysis.py',
             'scripts/l1_visual_shift_operations.py', 'scripts/l1_visual_shift_monitor.py']
    return {name: sha(root / name) for name in names if (root / name).is_file()}


# --- job and cell identity ---------------------------------------------------------------------
def training_jobs(cfg):
    """The six training jobs: one pool x two arms x three optimizer seeds."""
    jobs = []
    for pair in cfg['optimizer_seeds']:
        for arm in cfg['arms']:
            jobs.append({'id': digest([vs.PROTOCOL, protocol_digest(cfg), 'train', arm, pair])[:20],
                         'kind': 'train', 'arm': arm, 'optimizer_seed': pair,
                         'updates': FINAL_STEP,
                         'run': f"runs/l1_visual_shift_{protocol_digest(cfg)[:12]}/"
                                f"train_{arm.lower()}_seed{pair}",
                         'checkpoint': f"runs/l1_visual_shift_{protocol_digest(cfg)[:12]}/"
                                       f"train_{arm.lower()}_seed{pair}/checkpoints/step_{FINAL_STEP:06d}"})
    if len({job['id'] for job in jobs}) != MODEL_COUNT:
        raise ValueError('duplicate training job identity')
    if len({job['checkpoint'] for job in jobs}) != MODEL_COUNT:
        raise ValueError('two training jobs would land in one checkpoint')
    return jobs


def evaluation_cells(cfg, jobs=None):
    """The 30 evaluation cells: six models x five conditions, each on its seed-pair window."""
    jobs = training_jobs(cfg) if jobs is None else jobs
    windows = {window['seed_pair']: window for window in cfg['evaluation_windows']}
    pair_number = {seed: position + 1 for position, seed in enumerate(sorted(cfg['optimizer_seeds']))}
    cells = []
    for job in jobs:
        pair = pair_number[job['optimizer_seed']]
        window = windows[pair]
        for condition in CONDITIONS:
            cells.append({'id': digest([vs.PROTOCOL, protocol_digest(cfg), 'eval', job['id'],
                                       condition])[:20],
                          'kind': 'eval', 'arm': job['arm'], 'model_id': job['id'],
                          'optimizer_seed': job['optimizer_seed'], 'seed_pair': pair,
                          'condition': condition, 'checkpoint': job['checkpoint'],
                          'seed_base': window['seed_base'], 'count': window['count'],
                          'max_steps': cfg['evaluation']['max_steps'],
                          'run': f"runs/l1_visual_shift_{protocol_digest(cfg)[:12]}/"
                                 f"eval_{job['arm'].lower()}_seed{job['optimizer_seed']}_{condition}"})
    if len({cell['id'] for cell in cells}) != CELL_COUNT:
        raise ValueError('duplicate evaluation cell identity')
    return cells


def matrix(cfg):
    """The complete frozen matrix. An incomplete matrix is refused rather than partially run."""
    jobs = training_jobs(cfg)
    cells = evaluation_cells(cfg, jobs)
    return {'schema': 'l1-visual-shift-matrix-v1', 'protocol_digest': protocol_digest(cfg),
            'training_jobs': jobs, 'evaluation_cells': cells,
            'models': MODEL_COUNT, 'cells': CELL_COUNT, 'episodes': EPISODES,
            'conditions': list(CONDITIONS),
            'independent_data_cohorts': 0,
            'limits': ['One historical data pool; three seed pairs are not three acquisition cohorts.',
                       'Windows are reserved from a named-source census, not a proof of global disuse.']}


# --- budget --------------------------------------------------------------------------------------
def cost_forecast(cfg, training_seconds=None, evaluation_seconds=None, overhead_seconds=None):
    """The r6 forecast arithmetic. Missing measurements raise rather than guess."""
    if training_seconds is None:
        training_seconds = cfg['timing'].get('measured_training_seconds')
    if evaluation_seconds is None:
        evaluation_seconds = cfg['timing'].get('measured_evaluation_seconds')
    if overhead_seconds is None:
        overhead_seconds = cfg['timing'].get('overhead_seconds', 0.0)
    if not training_seconds or not evaluation_seconds:
        raise ValueError('a measured training and evaluation projection is required before the '
                         'forecast can be computed; do not substitute a hardware model')
    per_arm = sorted(training_seconds.items()) if isinstance(training_seconds, dict) else None
    if per_arm is None:
        raise ValueError('training projections must be reported per arm')
    control = training_seconds['C']
    treatment = training_seconds['T']
    eval_control = evaluation_seconds['C']
    eval_treatment = evaluation_seconds['T']
    subtotal = 3 * control + 3 * treatment + eval_control + eval_treatment + overhead_seconds
    forecast = cfg['budget']['contingency_multiplier'] * subtotal
    cap_hours = cfg['budget']['total_active_hours_cap']
    return {'schema': 'l1-visual-shift-cost-forecast-v1',
            'measured_training_seconds': training_seconds,
            'measured_evaluation_seconds': evaluation_seconds,
            'overhead_seconds': overhead_seconds,
            'contingency_multiplier': cfg['budget']['contingency_multiplier'],
            'subtotal_seconds': subtotal, 'forecast_seconds': forecast,
            'forecast_hours': forecast / 3600.0, 'cap_hours': cap_hours,
            'fits': forecast / 3600.0 <= cap_hours,
            'headroom_hours': cap_hours - forecast / 3600.0,
            'basis': 'measured whole-job projections and whole-job evaluation times, not summed '
                     'per-episode wall values; prefixes are counted once inside their own job'}


def reserve_check(cfg):
    """Confirm the reserved identities are still free as far as the named sources show."""
    audit = read_json(ROOT / 'reports/l1_visual_shift' / 'seed_window_audit.json') \
        if (ROOT / 'reports/l1_visual_shift' / 'seed_window_audit.json').is_file() else None
    if audit is None:
        return {'verdict': 'AUDIT_REQUIRED', 'note': 'no seed-window audit on disk yet'}
    return audit


# --- dispatch and status ---------------------------------------------------------------------------
def prepare(run_root, cfg, out):
    """Freeze the matrix and write the immutable manifests. Starts nothing.

    An existing freeze for the same protocol digest is re-read and re-reported rather than
    rewritten, so re-running the freeze cannot change what it already committed.
    """
    run_root = Path(run_root)
    digest12 = protocol_digest(cfg)[:12]
    if run_root.name != f'l1_visual_shift_{digest12}':
        raise ValueError('the run directory must be named after the protocol digest')
    jobs = training_jobs(cfg)
    cells = evaluation_cells(cfg, jobs)
    summary = {'schema': 'l1-visual-shift-freeze-summary-v1', 'run': str(run_root),
               'protocol_digest': protocol_digest(cfg), 'digest12': digest12,
               'training_jobs': len(jobs), 'evaluation_cells': len(cells),
               'models': MODEL_COUNT, 'episodes': EPISODES,
               'final_checkpoint_rule': 'step_005000 for every model, never validation-best',
               'execution_enabled': False,
               'authorization_required': 'explicit user launch instruction; the existence of this '
                                         'plan is not authorization'}
    freeze = run_root / 'FREEZE.json'
    if freeze.exists():
        if read_json(freeze) != summary:
            raise ValueError('an existing freeze for this run disagrees with the current protocol')
        return summary
    (run_root / 'manifests').mkdir(parents=True, exist_ok=True)
    _write(run_root / 'manifests' / 'TRAINING_JOBS.json', jobs)
    _write(run_root / 'manifests' / 'EVALUATION_CELLS.json', cells)
    _write(freeze, summary)
    if Path(out).resolve() != freeze.resolve():
        _write(Path(out), summary)
    return summary


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f'refusing to overwrite an existing manifest: {path}')
    path.write_text(__import__('json').dumps(value, indent=2) + '\n', encoding='utf-8')


def status(run_root, cfg):
    """Read-only progress for the monitor. Never starts, stops or rewrites anything."""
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
        training.append({'id': job['id'], 'arm': job['arm'], 'optimizer_seed': job['optimizer_seed'],
                         'status': terminal.get('status') or heartbeat.get('status') or 'NOT_STARTED',
                         'updates': heartbeat.get('updates', terminal.get('updates', 0)),
                         'elapsed_seconds': terminal.get('elapsed', heartbeat.get('elapsed')),
                         'final_checkpoint_present': (run / f'checkpoints/step_{FINAL_STEP:06d}'
                                                      / 'model.safetensors').is_file()})
    evaluation = []
    for cell in cells:
        run = ROOT / cell['run']
        gate = safe(run / 'gate.json')
        evaluation.append({'id': cell['id'], 'arm': cell['arm'], 'condition': cell['condition'],
                           'seed_base': cell['seed_base'],
                           'status': gate.get('verdict') or 'NOT_STARTED',
                           'valid': gate.get('valid'), 'successes': gate.get('successes')})
    return {'schema': 'l1-visual-shift-status-v1', 'run': str(run_root),
            'protocol_digest': protocol_digest(cfg),
            'training_models_complete': sum(1 for row in training
                                            if row['status'] == 'COMPLETE'),
            'models_expected': MODEL_COUNT,
            'evaluation_cells_pass': sum(1 for row in evaluation if row['status'] == 'PASS'),
            'cells_expected': CELL_COUNT,
            'training': training, 'evaluation': evaluation,
            'execution_enabled': False}


def completeness_ledger(run_root, cfg, out_csv):
    """TRAINING_COMPLETENESS.csv / CELL_COMPLETENESS.csv rows from recorded receipts only."""
    state = status(run_root, cfg)
    rows = []
    for row in state['training']:
        rows.append({'entity': 'training', 'id': row['id'], 'arm': row['arm'],
                     'optimizer_seed': row['optimizer_seed'], 'status': row['status'],
                     'updates': row['updates'], 'final_checkpoint': row['final_checkpoint_present']})
    for row in state['evaluation']:
        rows.append({'entity': 'evaluation', 'id': row['id'], 'arm': row['arm'],
                     'condition': row['condition'], 'seed_base': row['seed_base'],
                     'status': row['status'], 'valid': row['valid'], 'successes': row['successes']})
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return rows

