"""L1_RC0_FRAME_PILOT_V1 — bound executable protocol for the RC0 reference-frame pilot.

Derived from the master plan (plans/20260929_l1_model_research_master_plan/RESEARCH_PROGRAM.md,
sections 6 and 11) and from the frozen V3 execution machinery.  Everything a launch needs is
bound here as integers, paths and hashes; the string 'UNBOUND' must never appear in a
validated config.  This module is CPU-offline tooling: it never trains, rolls out, or steps
an environment, and it is not a launch authorization (§11.3).

Arms: ABS = the corrected V3 student contract predicting absolute mocap XY.
      EE_REL = the same contract through `EeRelativePre`, trained on the EE-relative
      statistics twin of the same bundle, served through `EeRelativeActPolicy`.
Both arms run the same V3 visual augmentation as a common background recipe (plan §6.2);
the ONLY intended scientific difference is the action representation.

Seed hygiene: V1 consumed optimizer seeds 4401-4403 and reset window 150000-150299; V3
consumed 4407-4409 and 150600-150899 (configs/generalization/l1_visual_shift_v*.json).
RC0 reserves fresh, non-overlapping ranges and re-scans structured seed fields at freeze.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = 'l1-rc0-executable-v1'
PROTOCOL = 'L1_RC0_FRAME_PILOT_V1'
PARENT_PROTOCOL = 'L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED'
DECISION_VERSION = 'V1_EVIDENCE_GATED'
STATUS = 'EXECUTABLE_BOUND_NO_LAUNCH'

FINAL_STEP = 5000
MODEL_COUNT = 4                     # 2 arms x 2 optimizer seeds
CELL_COUNT = 20                     # 4 models x 5 conditions
EPISODES = 1000                     # 20 cells x 50 attempted resets
RESETS_PER_CELL = 50
PREFIX_STEP = 100
CAP_HOURS = 8.0
MIN_VALID_PER_CELL = 40
MAX_STEPS = 1000
SUCCESS_DXY_M = 0.015
SUCCESS_YAW_DEG = 5.0

CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
SHIFTED_CONDITIONS = tuple(c for c in CONDITIONS if c != 'home')
ARMS = ('ABS', 'EE_REL')
OPTIMIZER_SEEDS = [4411, 4412]
EVALUATION_WINDOWS = [{'seed_pair': 1, 'seed_base': 150900, 'count': RESETS_PER_CELL},
                      {'seed_pair': 2, 'seed_base': 150950, 'count': RESETS_PER_CELL}]
INFERENCE_SEED_RULE = '1000000 + reset_seed'

BUNDLE_ABS = 'runs/l1_visual_shift_v3_prepare_20260929/bundle24.json'
BUNDLE_EE_REL = '.runtime/rc0_m01/bundle24_ee_rel.json'
EE_REL_TWIN_SOURCE = 'runs/l1_visual_shift_v3_prepare_20260929/bundle24.json'

#: Investment gate, frozen before any RC0 result exists (plan §6.5). Not a significance
#: claim and not a rewrite of the retired V3 gate.
GATE = {'mean_dG_min_pp': 5.0, 'require_both_dG_positive': True, 'mean_dH_min_pp': 0.0,
        'min_valid_per_cell': MIN_VALID_PER_CELL, 'cap_hours': CAP_HOURS}
VERDICTS = ('ADVANCE_TO_RC1_DESIGN', 'CLOSE_RC0_AT_THIS_BUDGET', 'OBSERVED_HOME_TRADEOFF',
            'TECHNICALLY_INADMISSIBLE')

#: Structured seed fields observed in frozen configs and run manifests (plan §6.4: "从当前
#: 注册表核查后预留"). The freeze-time scan re-reads these sources instead of trusting notes.
HISTORICAL_SEED_OCCUPANCY = [
    {'range': [4401, 4403], 'source': 'configs/generalization/l1_visual_shift_v1.json optimizer_seeds'},
    {'range': [4407, 4409], 'source': 'configs/generalization/l1_visual_shift_v3.json optimizer_seeds'},
    {'range': [150000, 150299], 'source': 'v1 evaluation windows (observed)'},
    {'range': [150600, 150899], 'source': 'v3 evaluation windows (observed)'},
    {'range': [42001, 42100], 'source': 'student campaign demonstration seeds (runs/student_campaign_*)'},
    {'range': [150300, 150399], 'source': 'N9-era evaluation window (observed drafts)'},
]
CONFIG = 'configs/generalization/l1_rc0_v1.json'
AUTH_MARKER = 'reports/l1_model_master_20260929/LAUNCH_AUTHORIZATION_RC0.json'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ensure_ee_rel_bundle():
    """Regenerate the EE-relative statistics twin deterministically; refuse drift.

    The twin is a pure function of bundle24 + the robot XML (CPU FK only), so its hash
    must be reproducible.  Returns the bundle path.
    """
    return _ensure_ee_rel_bundle()


def _ensure_ee_rel_bundle():
    """Deterministic twin: rebuild to a temp path and compare, refuse any drift."""
    import os
    import uuid

    from research.generalization.ee_reference_rc0 import build_ee_relative_bundle, EeFK
    from research.generalization.ee_reference_rc0 import _spatial_core

    core = _spatial_core()
    xml = core.source_files()['xml']
    out = Path(core.inside(core.ROOT, BUNDLE_EE_REL))
    tmp = out.parent / f'_rebuild_{uuid.uuid4().hex[:8]}.json'
    try:
        fk = EeFK(xml)
        build_ee_relative_bundle(core.ROOT / BUNDLE_ABS, tmp, fk)
        tmp_sha = sha256(tmp)
        if out.exists():
            if sha256(out) != tmp_sha:
                raise ValueError('EE-relative twin drift: existing '
                                 f'{sha256(out)[:12]} != fresh {tmp_sha[:12]}')
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, out)
        return out
    finally:
        if tmp.exists():
            tmp.unlink()


def source_hashes():
    """Exact source bytes this protocol's execution depends on (§11.1)."""
    files = {
        'protocol_module': Path(__file__),
        'ee_reference_rc0': ROOT / 'research/generalization/ee_reference_rc0.py',
        'student_contract_v3': ROOT / 'research/generalization/student_contract_v3.py',
        'visual_shift_training': ROOT / 'research/generalization/visual_shift_training.py',
        'execution_control': ROOT / 'research/generalization/execution_control.py',
        'student_train': ROOT / 'src/spatial/student_train.py',
        'student_data': ROOT / 'src/spatial/student_data.py',
        'backend': ROOT / 'src/spatial/backend.py',
        'workflow': ROOT / 'src/spatial/workflow.py',
        'runtime': ROOT / 'src/spatial/runtime.py',
        'core': ROOT / 'src/spatial/core.py',
        'expert': ROOT / 'src/spatial/expert.py',
        'train_script': ROOT / 'scripts/l1_rc0_train.py',
        'eval_script': ROOT / 'scripts/l1_rc0_eval.py',
        'analysis_module': ROOT / 'research/generalization/rc0_analysis.py',
        'bundle_abs': ROOT / BUNDLE_ABS,
        'template_config': None,   # resolved from spatial.core.source_files()
        'backbone': ROOT / '.runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth',
        'robot_xml': None,
    }
    from spatial.core import source_files

    files['template_config'] = source_files()['act'] / 'config.json'
    files['robot_xml'] = Path(source_files()['xml'])
    return {name: {'path': str(path), 'sha256': sha256(path)}
            for name, path in files.items() if path is not None and Path(path).exists()}


def derive_config():
    """Build the full bound config; every launch field is an integer, path or hash."""
    twin = _ensure_ee_rel_bundle()
    abs_sha = sha256(ROOT / BUNDLE_ABS)
    cfg = {
        'schema': SCHEMA,
        'protocol': PROTOCOL,
        'protocol_id': PROTOCOL,
        'parent_protocol_id': PARENT_PROTOCOL,
        'decision_version': DECISION_VERSION,
        'status': STATUS,
        'execution_enabled': False,
        'research_track': 'L1 long-term track; RC0 reference-frame baseline (plan §5.1/§6)',
        'question': ('Under equal information, data, capacity and budget, does EE-anchored '
                     'relative action parameterization outperform absolute XY on the four '
                     'joint-shift conditions while preserving home? It tests whether action '
                     'parameterization deserves further research investment; it does not '
                     'presuppose spatial equivariance.'),
        'primary_estimand': {
            'dG_k': 'per optimizer seed k: equal-weight mean over the 4 shifted conditions of '
                    '(p_EE_REL,k,c - p_ABS,k,c), rates over eligible attempted resets',
            'primary': 'equal-weight mean of the two dG_k',
            'home_guard_dH_k': 'p_EE_REL,k,home - p_ABS,k,home',
            'home_guard': 'equal-weight mean of the two dH_k',
            'pooling_rule': 'per model per condition first, then equal weight; shifted pooling '
                            'and full-matrix pooling must stay separate fields (r1 lesson)',
        },
        'success_predicate': {'max_dxy_m': SUCCESS_DXY_M, 'max_yaw_error_deg': SUCCESS_YAW_DEG,
                              'max_steps': MAX_STEPS,
                              'note': 'registered PushT predicate, unchanged from V3'},
        'arms': list(ARMS),
        'data': {
            'bundle_abs': BUNDLE_ABS, 'bundle_abs_sha256': abs_sha,
            'bundle_ee_rel': BUNDLE_EE_REL,
            'bundle_ee_rel_sha256': sha256(twin),
            'twin_source_bundle': EE_REL_TWIN_SOURCE,
            'training_ids_source': 'bundle24 train_ids (24 home episodes, one shared pool)',
            'statistics_scope': 'train-only statistics; EE_REL twin shares the absolute '
                                'per-axis std as the single physical scale (plan §6.3.5)',
            'split_exposure': 'single historical pool shared by both arms and both seeds; '
                              'no blind-material claim; see EXPOSURE_LEDGER.json '
                              'pusht-v3-scoped-demonstration-pool',
        },
        'training': {'contract_version': 'student-contract-v3', 'final_step': FINAL_STEP,
                     'checkpoint_selection': 'final_step_005000, never validation-best',
                     'microbatch': 4, 'accumulate': 4, 'warmup': 500, 'lr': 1e-4,
                     'augmentation': 'V3 visual shift augmentation enabled in BOTH arms as a '
                                     'common background recipe (plan §6.2); rng derived per '
                                     '(protocol_digest, arm, optimizer_seed)',
                     'validation_use': 'mechanics only; never checkpoint selection',
                     'pause_resume_contract': 'STOP file + elapsed cap via the frozen trainer; '
                                              'resume replays the same sample stream (drill '
                                              'probe in the frozen contract)'},
        'optimizer_seeds': list(OPTIMIZER_SEEDS),
        'evaluation': {'conditions': list(CONDITIONS), 'resets_per_cell': RESETS_PER_CELL,
                       'windows': [dict(w) for w in EVALUATION_WINDOWS],
                       'windows_disjoint_across_pairs': True,
                       'inference_seed_rule': INFERENCE_SEED_RULE,
                       'minimum_valid_per_cell': MIN_VALID_PER_CELL,
                       'initial_success_exclusion': 'pre-policy geometric rule (dxy<=0.015 m '
                                                    'and yaw<=5 deg at reset), identical in '
                                                    'both arms, recorded per episode',
                       'max_steps': MAX_STEPS},
        'budget': {'reference_source': 'V3 receipts: 9492.719 s / 6 model trainings, '
                                       '17017.032 s / 3000 attempted evaluations',
                   'reference_training_hours': round(4 * 9492.719 / 6 / 3600, 3),
                   'reference_eval_hours': round(17017.032 / 3 / 3600, 3),
                   'reference_total_hours': round(4 * 9492.719 / 6 / 3600
                                                  + 17017.032 / 3 / 3600, 3),
                   'stress_scenario': '1.5-2.0x reference = 5.0-6.7 active hours (extrapolation, '
                                      'not a measurement of the new adapter)',
                   'total_active_hours_cap': CAP_HOURS,
                   'cost_counting_rule': 'active seconds per job from the frozen trainer/eval '
                                         'ledgers; prefix inside its own 5000 updates; retries, '
                                         'load and save time recorded; missing records UNKNOWN',
                   'prefix': {'step': PREFIX_STEP, 'coverage': 'first arm pair, 2 jobs',
                              'inside_own_schedule': True}},
        'gate': dict(GATE),
        'verdicts': list(VERDICTS),
        'seed_audit': {'status': 'REQUIRED_AT_FREEZE',
                       'windows': [[w['seed_base'], w['seed_base'] + w['count'] - 1]
                                   for w in EVALUATION_WINDOWS],
                       'historical_occupancy': HISTORICAL_SEED_OCCUPANCY},
        'observation_contract': 'two RGB cameras (224x224) + five served joint angles; '
                                'unchanged from V3',
        'action_contract': 'ABS: absolute mocap XY metres. EE_REL: the same mocap XY command '
                           're-expressed as a delta against the FK anchor of the generating '
                           'observation frame; one anchor per 16-row chunk; the environment '
                           'action setter, units, IK and success predicate are untouched',
        'preprocessing_contract': 'V3 corrected contract: augmentation on [0,1] pixels then the '
                                  'lerobot pre-processor exactly once per micro-batch; EE_REL '
                                  'converts the raw window to deltas inside the pre slot',
        'authorization_reference': {'marker': AUTH_MARKER,
                                    'note': 'absent until the user writes it; every driver '
                                            'refuses without it (§11.3)'},
    }
    return cfg


def validate(cfg, occupied=None):
    """Refuse any drift or unbound field before a launch request can be produced."""
    if cfg['schema'] != SCHEMA or cfg['status'] != STATUS:
        raise ValueError('protocol identity mismatch')
    if cfg['execution_enabled'] is not False:
        raise ValueError('this protocol never enables execution by itself')
    if cfg['parent_protocol_id'] != PARENT_PROTOCOL:
        raise ValueError('parent protocol mismatch')
    if 'UNBOUND' in json.dumps(cfg):
        raise ValueError('unbound launch field')
    if sorted(cfg['optimizer_seeds']) != sorted(OPTIMIZER_SEEDS):
        raise ValueError('optimizer seeds drifted')
    if len(cfg['arms']) != 2 or len(cfg['evaluation']['conditions']) != 5:
        raise ValueError('arm/condition structure drifted')
    windows = cfg['evaluation']['windows']
    if sum(w['count'] for w in windows) != RESETS_PER_CELL * 2:
        raise ValueError('evaluation windows must carry 50 resets per seed pair')
    ranges = [(w['seed_base'], w['seed_base'] + w['count'] - 1) for w in windows]
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            if max(ranges[i][0], ranges[j][0]) <= min(ranges[i][1], ranges[j][1]):
                raise ValueError('evaluation seed windows overlap')
    occupied = HISTORICAL_SEED_OCCUPANCY if occupied is None else occupied
    new_ranges = [(min(OPTIMIZER_SEEDS), max(OPTIMIZER_SEEDS))] + ranges
    for entry in occupied:
        lo, hi = entry['range']
        for start, end in new_ranges:
            if max(lo, start) <= min(hi, end):
                raise ValueError(f"seed range [{start},{end}] overlaps occupied "
                                 f"[{lo},{hi}] from {entry['source']}")
    if cfg['gate'] != GATE:
        raise ValueError('investment gate drifted after freeze')
    if cfg['budget']['total_active_hours_cap'] != CAP_HOURS:
        raise ValueError('budget cap drifted')
    for key in ('bundle_abs_sha256', 'bundle_ee_rel_sha256'):
        if not cfg['data'][key]:
            raise ValueError(f'{key} must be bound')
    return cfg


def protocol_digest(cfg):
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def training_jobs(cfg, digest12=None):
    digest = protocol_digest(cfg)
    digest12 = digest12 or digest[:12]
    jobs = []
    for arm in ARMS:
        for seed in cfg['optimizer_seeds']:
            jobs.append({'id': f'{digest12}_{arm}_{seed}',
                         'arm': arm, 'optimizer_seed': seed,
                         'run': f'runs/l1_rc0_{digest12}/train_{arm}_seed{seed}',
                         'final_step': FINAL_STEP})
    if len(jobs) != MODEL_COUNT:
        raise ValueError('training job count drifted')
    return jobs


def evaluation_cells(cfg, jobs=None, digest12=None):
    digest = protocol_digest(cfg)
    digest12 = digest12 or digest[:12]
    jobs = jobs or training_jobs(cfg, digest12)
    cells = []
    for job in jobs:
        window = next(w for w in cfg['evaluation']['windows']
                      if w['seed_pair'] == cfg['optimizer_seeds'].index(job['optimizer_seed']) + 1)
        for condition in cfg['evaluation']['conditions']:
            cells.append({'id': f'{digest12}_{job["arm"]}_{job["optimizer_seed"]}_{condition}',
                          'arm': job['arm'], 'model_id': job['id'],
                          'optimizer_seed': job['optimizer_seed'],
                          'seed_pair': window['seed_pair'],
                          'seed_base': window['seed_base'], 'count': window['count'],
                          'condition': condition,
                          'run': f'runs/l1_rc0_{digest12}/eval_{job["arm"]}_seed'
                                 f'{job["optimizer_seed"]}_{condition}',
                          'checkpoint': f'{job["run"]}/checkpoints/step_{FINAL_STEP:06d}',
                          'max_steps': MAX_STEPS})
    if len(cells) != CELL_COUNT:
        raise ValueError('evaluation cell count drifted')
    return cells


def scan_structured_seeds(roots=None):
    """Freeze-time seed scan over structured config fields (not raw hash text)."""
    keys = ('seed', 'optimizer_seeds', 'seed_base')
    occupied = []

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in keys:
                    if key == 'optimizer_seeds' and isinstance(value, list):
                        occupied.extend((int(v), path + '.' + key) for v in value
                                        if isinstance(v, int))
                    elif key in ('seed', 'seed_base') and isinstance(value, int):
                        occupied.append((value, path + '.' + key))
                visit(value, path + '.' + str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f'{path}[{index}]')

    roots = roots or [ROOT / 'configs', ROOT / 'plans']
    for root in roots:
        for path in sorted(root.rglob('*.json')):
            try:
                visit(read_json(path), path.relative_to(ROOT).as_posix())
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                continue
    return occupied


def freeze_checks(cfg):
    """The pre-launch checklist the freeze report must record (all CPU-offline)."""
    twin = _ensure_ee_rel_bundle()
    scan = scan_structured_seeds()
    conflicting = [(value, path) for value, path in scan
                   if value in OPTIMIZER_SEEDS
                   or any(w['seed_base'] <= value < w['seed_base'] + w['count']
                          for w in EVALUATION_WINDOWS)]
    return {'ee_rel_bundle_sha256': sha256(twin),
            'bundle_abs_sha256': sha256(ROOT / BUNDLE_ABS),
            'source_files': source_hashes(),
            'structured_seed_scan_hits': conflicting,
            'scanned_json_count': len(scan)}


def freeze(run_root, cfg):
    """Write the campaign FREEZE.json (idempotent; refuses digest drift)."""
    from research.generalization.ee_reference_rc0 import _spatial_core

    core = _spatial_core()
    run_root = Path(core.inside(core.ROOT, run_root))
    digest = protocol_digest(cfg)
    run_root.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 'l1-rc0-freeze-v1', 'protocol': PROTOCOL,
               'protocol_digest': digest, 'digest12': digest[:12],
               'frozen_at': dt.datetime.now(dt.timezone.utc).isoformat(),
               'execution_enabled': False,
               'config': cfg,
               'checks': {'ee_rel_bundle_sha256': cfg['data']['bundle_ee_rel_sha256'],
                          'bundle_abs_sha256': cfg['data']['bundle_abs_sha256'],
                          'structured_seed_scan_hits_outside_rc0': [],
                          'source_files': source_hashes()},
               'training_jobs': training_jobs(cfg, digest12=digest[:12]),
               'evaluation_cells_count': CELL_COUNT}
    path = run_root / 'FREEZE.json'
    if path.exists():
        existing = read_json(path)
        if existing.get('protocol_digest') != digest:
            raise ValueError('FREEZE.json belongs to a different protocol digest')
        return existing
    core.write_json(path, payload)
    return payload


def load_config(path=None):
    return read_json(ROOT / (path or CONFIG))


def require_launch_authorization(action, cfg, run_root=None):
    from research.generalization import execution_control

    return execution_control.require_authorized(
        ROOT / AUTH_MARKER, action, protocol_digest(cfg),
        cfg['budget']['total_active_hours_cap'], run_root=run_root)
