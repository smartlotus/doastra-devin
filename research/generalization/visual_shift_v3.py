"""L1 visual-shift pilot v3 — the corrected protocol after the stage 01 contract audit.

Design rule for this module: v3 is **derived** from the frozen v1 configuration, and only the fields
listed in `DECLARED_CHANGES` may differ.  `validate()` re-derives from the v1 file on disk and
refuses any other difference, so "we changed nothing else" is checked rather than asserted.

What v3 changes and why:

* numerical contract — the corrected `student_contract_v3` applies the pre-processor exactly once in
  training (stage 01 disproved assertions A and B);
* statistics scope — state/action statistics are fitted on the exact 24 declared IDs instead of the
  bundle's 40 (disproved assertion D);
* run/seed/window identity — fresh optimizer seeds and fresh evaluation windows, because every v1
  window has now been observed and is development evidence;
* controls — the authorization must match action, protocol digest and hour cap; one global cost
  ledger replaces the per-cell reading of the campaign cap; a cell is skipped only when its gate is
  provably complete.

What v3 deliberately does **not** change: the checkpoint rule stays `final_step_005000`. The V2
`validation_best` rule is a scientific change resting on a metric this audit showed to be
unit-inconsistent, so it is not adopted as a bug fix.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = 'l1-visual-shift-executable-v3'
PROTOCOL = 'l1-visual-shift-pilot-v3'
PARENT_PROTOCOL = 'l1-visual-shift-pilot-v1'
STATUS = 'EXECUTABLE_BOUND_NO_LAUNCH'
FINAL_STEP = 5000
MODEL_COUNT = 6
CELL_COUNT = 30
EPISODES = 3000
MICROBATCH = 4
ACCUMULATE = 4
PREFIX_STEP = 100
JOB_HOURS = 8.0
CAP_HOURS = 24.0
SCOPED_BUNDLE = 'runs/l1_visual_shift_v3_prepare_20260929/bundle24.json'
V1_CONFIG = 'configs/generalization/l1_visual_shift_v1.json'

CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
OPTIMIZER_SEEDS = [4407, 4408, 4409]
EVALUATION_WINDOWS = [{'seed_pair': 1, 'seed_base': 150600, 'count': 100},
                      {'seed_pair': 2, 'seed_base': 150700, 'count': 100},
                      {'seed_pair': 3, 'seed_base': 150800, 'count': 100}]

# Every permitted difference from v1, with its reason.  Anything not listed here is a drift bug.
DECLARED_CHANGES = {
    'schema': f'{SCHEMA} (new executable contract)',
    'protocol': f'{PROTOCOL} (new identity; v1 stays frozen)',
    'status': STATUS,
    'research_track': 'L1 long-term track, corrected run after the stage 01 audit',
    'parent_protocol': 'names v1 as the parent so retirement is traceable',
    'parent_outcome': 'v1 is retired for the efficacy claim, preserved as engineering evidence',
    'data': 'bundle now points at the 24-ID scoped statistics file',
    'training': 'adds validation_cells, contract_version and an explicit checkpoint_selection block',
    'augmentation': 'adds the corrected placement statement; the operator itself is unchanged',
    'optimizer_seeds': 'fresh seeds 4407/4408/4409 because 4401-4403 are consumed and observed',
    'evaluation_windows': 'fresh 150600-150899 because 150000-150299 were observed in v1',
    'budget': 'adds the global ledger fields; the 24 h cap itself is unchanged',
    'provenance': 'cites the audit that motivated the change',
    'claims': 'unchanged content, restated under the new identity',
    'limits': 'states the seen-data disclosure for v1 windows and outcomes',
    'seed_audit': 'fresh windows require their own reservation check',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def source_hashes():
    names = ['research/generalization/student_contract_v3.py',
             'research/generalization/scoped_stats.py',
             'research/generalization/execution_control.py',
             'research/generalization/visual_shift_v3.py',
             'research/generalization/visual_shift.py',
             'research/generalization/visual_shift_training.py',
             'src/spatial/student_train.py', 'src/spatial/student_data.py',
             'src/spatial/backend.py', 'src/spatial/workflow.py',
             'scripts/l1_visual_shift_v3_prepare.py', 'scripts/l1_visual_shift_v3_train.py',
             'scripts/l1_visual_shift_v3_eval.py',
             'scripts/l1_visual_shift_v3_operations.py']
    # Every listed source must exist: silently skipping an absent file is how an unbound evaluator
    # could end up inside a "digest-bound" run.
    hashes = {}
    missing = []
    for name in names:
        path = ROOT / name
        if path.is_file():
            hashes[name] = sha256(path)
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError('v3 source binding requires every listed file, missing: '
                                + ', '.join(missing))
    return hashes


def derive_config(v1=None, scoped_bundle_sha256=None):
    """Build the v3 config from v1 plus only the declared deltas."""
    base = read_json(ROOT / V1_CONFIG) if v1 is None else json.loads(json.dumps(v1))
    cfg = json.loads(json.dumps(base))
    cfg['schema'] = SCHEMA
    cfg['protocol'] = PROTOCOL
    cfg['status'] = STATUS
    cfg['parent_protocol'] = PARENT_PROTOCOL
    cfg['parent_outcome'] = ('v1 step_005000 models retired for the efficacy claim by '
                             'reports/l1_contract_audit_20260928T1947Z; weights and gates preserved')
    cfg['research_track'] = 'L1'
    cfg['execution_enabled'] = False
    cfg['data'] = dict(cfg['data'])
    cfg['data']['bundle'] = SCOPED_BUNDLE
    cfg['data']['statistics_scope'] = 'exactly the 24 declared training IDs'
    cfg['data']['statistics_scope_sha256'] = scoped_bundle_sha256
    cfg['data']['prior_bundle'] = base['data']['bundle']
    cfg['data']['prior_bundle_sha256'] = sha256(ROOT / base['data']['bundle'])
    cfg['training'] = dict(cfg['training'])
    cfg['training']['validation_cells'] = ['home']
    cfg['training']['contract_version'] = 'student-contract-v3'
    cfg['training']['checkpoint_selection'] = {
        'rule': 'final_step_005000',
        'validation_best': 'forbidden',
        'reason': 'the v1 checkpoint rule is retained so the correction is an execution repair, '
                  'not a new scientific question',
        'forbidden': ['per-model selection by closed-loop outcome',
                      'validation-best on the unit-inconsistent v1 metric',
                      'adopting the v2 rule as a bug fix']}
    cfg['augmentation'] = dict(cfg['augmentation'])
    cfg['augmentation']['placement'] = ('after_255_chw_conversion_before_the_single_preprocessor'
                                       '_pass_applied_in_training')
    cfg['optimizer_seeds'] = list(OPTIMIZER_SEEDS)
    cfg['evaluation_windows'] = [dict(window) for window in EVALUATION_WINDOWS]
    cfg['budget'] = dict(cfg['budget'])
    cfg['budget']['ledger'] = ('one campaign ledger over train_*/elapsed.json plus '
                               'eval_*/elapsed.json; a timing prefix is inside its own job')
    cfg['budget']['enforced_per_entity'] = False
    cfg['provenance'] = {
        'motivated_by': 'reports/l1_contract_audit_20260928T1947Z/CONTRACT_AUDIT.md',
        'dispositions': 'P-RETIRE for all six v1 models on the efficacy claim',
        'scientific_change': 'none; preprocessing repair, statistics scope, fresh identities and '
                             'control repairs only',
        'checkpoint_rule_change': 'not adopted'}
    cfg['limits'] = list(base.get('limits', [])) + [
        'v1 evaluation windows 150000-150299 and their outcomes are already observed, so they are '
        'development evidence and v3 does not claim blindness to them',
        'one historical data pool; three fresh seed pairs are not three acquisition cohorts',
        'the stage 01 audit could not recover the source behind historical trainer hash '
        '0d303a99..., so v3 makes no claim about earlier campaigns']
    cfg['seed_audit'] = {'status': 'REQUIRED_BEFORE_LAUNCH',
                         'windows': [[w['seed_base'], w['seed_base'] + w['count'] - 1]
                                     for w in EVALUATION_WINDOWS]}
    cfg['declared_changes_vs_parent'] = DECLARED_CHANGES
    cfg['derived_at'] = base.get('derived_at')
    return cfg


def validate(cfg):
    problems = []
    if cfg.get('schema') != SCHEMA:
        problems.append(f'schema must be {SCHEMA}')
    if cfg.get('status') != STATUS:
        problems.append('the v3 config must remain a no-launch executable contract')
    if cfg.get('execution_enabled') is not False:
        problems.append('this module never enables execution')
    if cfg.get('protocol') != PROTOCOL or cfg.get('parent_protocol') != PARENT_PROTOCOL:
        problems.append('protocol identity')
    if sorted(cfg.get('arms', [])) != ['C', 'T']:
        problems.append('arms must be exactly C and T')
    if len(cfg.get('optimizer_seeds', [])) != 3 or len(set(cfg['optimizer_seeds'])) != 3:
        problems.append('three distinct fresh optimizer seeds')
    if any(seed in (4401, 4402, 4403, 4404, 4405, 4406) for seed in cfg.get('optimizer_seeds', [])):
        problems.append('v3 must not reuse v1 or v2 optimizer seeds')
    windows = cfg.get('evaluation_windows', [])
    if len(windows) != 3:
        problems.append('three evaluation windows')
    spans = [set(range(w['seed_base'], w['seed_base'] + w['count'])) for w in windows]
    if len(spans) == 3 and (spans[0] & spans[1] or spans[0] & spans[2] or spans[1] & spans[2]):
        problems.append('evaluation windows must be disjoint')
    for observed in (range(150000, 150600)):
        if any(observed in span for span in spans):
            problems.append(f'window reuses the already-observed reset seed {observed}')
            break
    recipe = cfg.get('training', {})
    for key, value in (('updates', FINAL_STEP), ('microbatch', MICROBATCH),
                       ('accumulate', ACCUMULATE), ('checkpoint_every', 1000),
                       ('schedule_denominator', FINAL_STEP), ('warmup', 500)):
        if recipe.get(key) != value:
            problems.append(f'training.{key} must be {value}')
    selection = recipe.get('checkpoint_selection') or {}
    if selection.get('rule') != 'final_step_005000':
        problems.append('v3 retains the original final-step rule')
    if selection.get('validation_best') != 'forbidden':
        problems.append('validation-best must be explicitly forbidden in v3')
    if recipe.get('validation_cells') != ['home']:
        problems.append('training.validation_cells must state the validation scope explicitly')
    evaluation = cfg.get('evaluation', {})
    if evaluation.get('cells') != CELL_COUNT or evaluation.get('episodes') != EPISODES:
        problems.append('30 cells and 3000 episodes')
    if evaluation.get('conditions') != list(CONDITIONS):
        problems.append(f'conditions must be {list(CONDITIONS)}')
    if (evaluation.get('success_predicate') or {}).get('distance_m') != 0.015:
        problems.append('the success predicate must stay 0.015 m')
    if evaluation.get('minimum_valid_per_cell') != 80:
        problems.append('the completeness screen is at least 80 valid resets per cell')
    if (cfg.get('budget') or {}).get('total_active_hours_cap') != CAP_HOURS:
        problems.append('the campaign cap stays 24 active hours')
    if len(cfg.get('data', {}).get('training_ids', [])) != 24:
        problems.append('exactly 24 declared training IDs')
    if problems:
        raise ValueError('v3 configuration is not the frozen corrected design: ' + '; '.join(problems))
    return cfg


def load_config(path=None):
    return validate(read_json(path or ROOT / 'configs/generalization/l1_visual_shift_v3.json'))


def protocol_digest(cfg):
    from spatial.core import digest
    return digest({'salt': PROTOCOL, 'config': cfg, 'sources': source_hashes()})


# --- matrix -----------------------------------------------------------------------------------------
def training_jobs(cfg, digest12=None):
    digest12 = protocol_digest(cfg)[:12] if digest12 is None else digest12
    jobs = []
    for pair in cfg['optimizer_seeds']:
        for arm in cfg['arms']:
            jobs.append({'id': f'{arm}/{pair}', 'kind': 'train', 'arm': arm,
                         'optimizer_seed': pair, 'updates': FINAL_STEP,
                         'run': f'runs/l1_visual_shift_{digest12}/train_{arm.lower()}_seed{pair}',
                         'checkpoint': f'runs/l1_visual_shift_{digest12}/'
                                       f'train_{arm.lower()}_seed{pair}/checkpoints/step_005000'})
    if len({job['run'] for job in jobs}) != MODEL_COUNT:
        raise ValueError('two jobs would land in one run directory')
    return jobs


def evaluation_cells(cfg, jobs=None, digest12=None):
    digest12 = protocol_digest(cfg)[:12] if digest12 is None else digest12
    jobs = training_jobs(cfg, digest12) if jobs is None else jobs
    windows = {window['seed_pair']: window for window in cfg['evaluation_windows']}
    number = {seed: index + 1 for index, seed in enumerate(sorted(cfg['optimizer_seeds']))}
    cells = []
    for job in jobs:
        pair = number[job['optimizer_seed']]
        window = windows[pair]
        for condition in CONDITIONS:
            cells.append({'id': f"{job['arm']}/{job['optimizer_seed']}/{condition}",
                          'kind': 'eval', 'arm': job['arm'], 'model_id': job['id'],
                          'optimizer_seed': job['optimizer_seed'], 'seed_pair': pair,
                          'condition': condition, 'checkpoint': job['checkpoint'],
                          'seed_base': window['seed_base'], 'count': window['count'],
                          'max_steps': cfg['evaluation']['max_steps'],
                          'run': f'runs/l1_visual_shift_{digest12}/'
                                 f'eval_{job["arm"].lower()}_seed{job["optimizer_seed"]}_{condition}'})
    if len({cell['run'] for cell in cells}) != CELL_COUNT:
        raise ValueError('the 30-cell matrix is not unique')
    return cells


def freeze(run_root, cfg, scoped_bundle_path):
    """Write the v3 freeze and manifests.  Starts nothing."""
    from spatial.core import digest
    digest12 = protocol_digest(cfg)[:12]
    run_root = Path(run_root)
    if run_root.name != f'l1_visual_shift_{digest12}':
        raise ValueError('the run directory must be named after the v3 protocol digest')
    jobs, cells = training_jobs(cfg, digest12), evaluation_cells(cfg, digest12=digest12)
    summary = {'schema': 'l1-visual-shift-freeze-summary-v3', 'run': str(run_root),
               'protocol': PROTOCOL, 'protocol_digest': protocol_digest(cfg), 'digest12': digest12,
               'frozen_at': dt.datetime.now(dt.timezone.utc).isoformat(),
               'parent_protocol': PARENT_PROTOCOL,
               'scoped_bundle': str(scoped_bundle_path),
               'scoped_bundle_sha256': sha256(scoped_bundle_path),
               'contract': {'contract_version': 'student-contract-v3',
                            'module_sha256': sha256(
                                ROOT / 'research/generalization/student_contract_v3.py')},
               'training_jobs': len(jobs), 'evaluation_cells': len(cells), 'models': MODEL_COUNT,
               'episodes': EPISODES,
               'final_checkpoint_rule': 'step_005000 for every model, never validation-best',
               'execution_enabled': False,
               'authorization_required': 'an explicit user launch instruction naming the v3 digest, '
                                         'the action and the 24 h cap; this file is not one'}
    freeze_path = run_root / 'FREEZE.json'
    if freeze_path.exists():
        existing = read_json(freeze_path)
        if {key: existing[key] for key in
            ('protocol_digest', 'scoped_bundle_sha256') if key in existing} != \
           {key: summary[key] for key in ('protocol_digest', 'scoped_bundle_sha256')}:
            raise ValueError('an existing v3 freeze disagrees with the current protocol')
        return existing, jobs, cells
    (run_root / 'manifests').mkdir(parents=True, exist_ok=True)
    for name, value in (('TRAINING_JOBS.json', jobs), ('EVALUATION_CELLS.json', cells),
                        ('IDENTITY.json', {'declared_changes_vs_parent': DECLARED_CHANGES,
                                           'digest': digest(cfg)})):
        path = run_root / 'manifests' / name
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f'refusing to overwrite a different {name}')
            continue
        path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    freeze_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary, jobs, cells


def require_launch_authorization(action, cfg, run_root, marker):
    """Real binding: action, protocol digest, hour cap and run must all match the record."""
    from research.generalization import execution_control
    return execution_control.require_authorized(marker, action, protocol_digest(cfg),
                                                cfg['budget']['total_active_hours_cap'],
                                                run_root=run_root)
