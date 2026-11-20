"""N9 spatial response study: preflight, freeze, launch, status and resume for one 78-cell matrix.

Specification: plans/20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md. Configuration:
configs/n9_spatial_response.json. Six existing frozen checkpoints, 13 conditions, 100 fresh resets per
cell: 78 cells, 7,800 attempted episodes, no training.

This is a separate coordinator. It reuses the verified rollout and record-writing code from
`scripts/n6c_batched_eval.py` (Diffusion, batch 10) and `spatial.backend.RealBackend` (ACT, batch 1)
without changing what those runners do for the historical N6/N7/N8 runs: the only thing N9 takes from
them is a group of jobs in and the same records out. N9 does not import their `validate`, their plan
builder or their `home`-only catalog.

Why a new job identity: the shared key is derived from the condition *id*. A condition id is a label,
and a label reused with different offsets would collide with committed evidence, so every N9 job
hashes the protocol, the evaluator and code identity, the checkpoint and processor digests, the full
condition geometry (id, kind and delta), the reset seed, the repeat, the inference seed and the step
limit. Two jobs differ if any of those differ, and one job cannot be written twice under two meanings.

Why a frozen batch table: the batched evaluator groups whatever is pending at resume time, which
packs unfinished slots into a newly composed batch and so changes the shared RNG stream a result was
produced under. N9 writes `batches.json` before its first rollout and refuses a resume whose table
does not match, so a partially persisted batch keeps its membership and slot assignment.

Usage (read-only first):
    python -B scripts/n9_spatial_eval.py --preflight
    python -B scripts/n9_spatial_eval.py --audit-seeds
    python -B scripts/n9_spatial_eval.py --audit-support
    python -B scripts/n9_spatial_eval.py --audit-geometry
    python -B scripts/n9_spatial_eval.py --freeze --run runs/n9_spatial_response_<freeze_id>
    python -B scripts/n9_spatial_eval.py --status --run runs/n9_spatial_response_<freeze_id>
    python -B scripts/n9_spatial_eval.py --start-detached --run ... --confirm-frozen   # needs authorization
    python -B scripts/n9_spatial_eval.py --pause            # writes the project STOP marker
Nothing here launches, and no flag of its own accord grants a launch: --launch additionally requires
the freeze record and the --confirm-frozen authorization this script never sets for itself.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from spatial.core import (conditions, digest, file_hash, inside, read_json, stable_key,  # noqa: E402
                          write_json, yaw_error)
from spatial.runtime import ProjectLock, check_runtime, code_fingerprint  # noqa: E402
from spatial.student_train import verify_checkpoint  # noqa: E402
from spatial.workflow import verify_records  # noqa: E402
from spatial.control import process_identity, process_alive, safe_json  # noqa: E402

import n6c_batched_eval as batched  # noqa: E402
import n9_resume_support as resume_support

CONFIG = ROOT / 'configs/n9_spatial_response.json'
# The registered stage path. A freeze is expected to land in a directory named after the matrix it
# froze -- runs/n9_spatial_response_<first twelve digits of the matrix digest> -- and --preflight
# prints that name, but the runner does not choose the operator's path for them: --start-detached
# without --run means the registered path above, same as every other stage.
DEFAULT_RUN = ROOT / 'runs/n9_spatial_response'
RUN = DEFAULT_RUN
SCHEMA = 'n9-spatial-response-v1'
PROTOCOL = 'n9-spatial-response-v1'
EVALUATOR_DIFFUSION = 'n9-spatial-batched-v1'
EVALUATOR_ACT = 'n9-spatial-single-v1'
JOB_SALT = 'n9-spatial-response-v1'
UNLAUNCHABLE = 'DESIGN_ONLY_NOT_LAUNCHABLE'
GATE_UNMET = ('PENDING', 'PENDING_PREFLIGHT', 'NOT RUN', 'NOT STARTED')
N9_RUNTIME_ENTRY = 'n9_spatial_eval'
N9_REPORT_ENTRY = 'n9_spatial_report'
FORMAL_PREFIXES = ('n9',)
PENDING_KEYS = ('n8_closure_accepted', 'checkpoint_identity_audit', 'demonstration_support_audit',
                'seed_audit', 'geometry_audit', 'freeze', 'rehearsal')
EXIT_DONE, EXIT_PAUSED, EXIT_FAILED = 0, 3, 1
MODEL_IDS = ('act_d24_3101', 'act_d24_3102', 'diffusion_d24_4301', 'diffusion_d24_4302',
             'diffusion_d24_4303', 'diffusion_d24_4304')
CONDITION_IDS = ('home', 'joint_x_m020', 'joint_x_m010', 'joint_x_p010', 'joint_x_p020',
                 'joint_y_m020', 'joint_y_m010', 'joint_y_p010', 'joint_y_p020',
                 'target_x_m020', 'target_x_p020', 'target_y_m020', 'target_y_p020')


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class Blocked(RuntimeError):
    """A gate that has not been met. Reported as a refusal, never as a silent skip."""


def load_config(path=None) -> dict:
    return read_json(Path(path) if path else CONFIG)


def declared_conditions() -> dict:
    """The catalog the code already knows, so the config cannot invent a geometry."""
    return {row['id']: row for row in conditions()}


def millimetres(delta) -> list:
    return [round(value * 1000.0, 9) for value in delta]


def validate(c: dict) -> dict:
    """Refuse anything that is not the frozen 13 x 6 x 100 matrix, exactly.

    The counts are recomputed from the matrix rather than read from the config: a design where someone
    edits `num_cells` and not the catalog is the same class of defect as one where they edit the
    catalog, and both must be caught by the same check.
    """
    problems = []
    if c.get('status') == UNLAUNCHABLE:
        raise ValueError(f'{UNLAUNCHABLE}: the planning draft is not an executable configuration')
    if c.get('schema') != SCHEMA:
        problems.append(f'schema must be {SCHEMA!r}, got {c.get("schema")!r}')
    if c.get('protocol') != PROTOCOL:
        problems.append(f'protocol must be {PROTOCOL!r}')
    if c.get('design_status_rejected') != UNLAUNCHABLE:
        problems.append(f'the runner must record the design status it refuses: {UNLAUNCHABLE}')
    for block, kind in (('conditions', list), ('models', list), ('evaluation', dict),
                        ('rehearsal', dict), ('budget', dict), ('gates', dict),
                        ('acceptance_evidence', dict), ('analysis', dict)):
        if not isinstance(c.get(block), kind):
            problems.append(f'{block} must be present and a {kind.__name__}')
    for block, keys in (('evaluation', ('seed_base', 'count_per_cell', 'repeats', 'max_steps',
                                        'success_predicate', 'num_models', 'num_conditions',
                                        'num_cells', 'num_episodes')),
                        ('rehearsal', ('seed_base', 'count_per_cell', 'models', 'conditions',
                                       'episodes', 'hours_cap', 'root')),
                        ('budget', ('total_active_hours_cap', 'cell_active_hours_cap',
                                    'gpu_workers', 'estimated_active_hours'))):
        missing = [key for key in keys if key not in (c.get(block) or {})]
        if missing:
            problems.append(f'{block} is missing {missing}')
    if problems:
        raise ValueError('N9 configuration is not the frozen design: ' + '; '.join(problems))
    catalog = declared_conditions()
    rows = c['conditions']
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        problems.append('condition ids are not unique')
    if set(ids) != set(CONDITION_IDS):
        problems.append(f'the 13 registered condition ids are required, got {sorted(set(ids) ^ set(CONDITION_IDS))}')
    for row in rows:
        known = catalog.get(row['id'])
        if known is None:
            problems.append(f'condition {row["id"]} is not in the shared catalog')
            continue
        if [float(v) for v in row['delta']] != [float(v) for v in known['delta']]:
            problems.append(f'condition {row["id"]} delta {row["delta"]} disagrees with the catalog '
                            f'{known["delta"]}')
        if row['kind'] != known['kind']:
            problems.append(f'condition {row["id"]} kind {row["kind"]} != {known["kind"]}')
        if abs(max(millimetres(row['delta'])) if row['delta'] else 0) > 150:
            problems.append(f'condition {row["id"]} is outside the 0.15 m implementation envelope')
    if sum(1 for row in rows if row['kind'] == 'joint') != 8:
        problems.append('the primary study is eight joint displacements')
    if sum(1 for row in rows if row['kind'] == 'target') != 4:
        problems.append('the secondary study is four target-only displacements')
    models = c.get('models') or []
    if sorted(m['id'] for m in models) != sorted(MODEL_IDS):
        problems.append(f'the six registered checkpoint ids are required, got {sorted(m["id"] for m in models)}')
    if len({m['checkpoint'] for m in models}) != len(models):
        problems.append('two models share one checkpoint')
    for model in models:
        want = 1 if model['policy'] == 'act' else 10
        if model.get('batch') != want:
            problems.append(f'{model["id"]}: batch must be {want} for {model["policy"]}')
        if model.get('mode') not in ('act_a0', 'diffusion'):
            problems.append(f'{model["id"]}: unknown mode {model.get("mode")!r}')
        if Path(model['checkpoint']).is_absolute() or not model['checkpoint'].startswith('runs/'):
            problems.append(f'{model["id"]}: checkpoint must be a project-relative path under runs/')
        if model.get('updates') not in (1000, 4000):
            problems.append(f'{model["id"]}: unexpected update count')
    evaluation = c.get('evaluation') or {}
    if evaluation.get('count_per_cell') != 100 or evaluation.get('repeats') != 1:
        problems.append('one rollout per reset, 100 resets per cell')
    if evaluation.get('max_steps') != 1000:
        problems.append('the step limit is 1000')
    predicate = evaluation.get('success_predicate') or {}
    if (float(predicate.get('distance_m', 0)), float(predicate.get('yaw_deg', 0))) != (0.015, 5.0):
        problems.append('the registered predicate is distance <= 0.015 m and yaw error <= 5 degrees')
    computed = {'num_models': len(models), 'num_conditions': len(rows),
                'num_cells': len(models) * len(rows),
                'num_episodes': len(models) * len(rows) * int(evaluation.get('count_per_cell') or 0)}
    for key, value in computed.items():
        if evaluation.get(key) != value:
            problems.append(f'evaluation.{key} says {evaluation.get(key)}, the matrix computes {value}')
    if computed['num_cells'] != 78 or computed['num_episodes'] != 7800:
        problems.append('the frozen matrix is 78 cells and 7,800 episodes')
    pairs = {f'{model["id"]}/{row["id"]}' for model in models for row in rows}
    if len(pairs) != computed['num_cells']:
        problems.append(f'the matrix holds {len(pairs)} distinct model/condition pairs, not '
                        f'{computed["num_cells"]}')
    rehearsal = c.get('rehearsal') or {}
    formal = set(range(evaluation['seed_base'], evaluation['seed_base'] + evaluation['count_per_cell']))
    dev = set(range(rehearsal['seed_base'], rehearsal['seed_base'] + rehearsal['count_per_cell']))
    if formal & dev:
        problems.append('the rehearsal window overlaps the formal window')
    if sorted(rehearsal.get('models') or []) != ['act_d24_3101', 'diffusion_d24_4301']:
        problems.append('the rehearsal is one fixed ACT checkpoint and the seed-4301 Diffusion model')
    if sorted(rehearsal.get('conditions') or []) != ['home', 'joint_x_p020']:
        problems.append('the rehearsal runs home plus joint_x_p020')
    budget = c.get('budget') or {}
    if not (0 < budget.get('total_active_hours_cap', 0) <= 168):
        problems.append('the campaign cap must be a positive number of active hours')
    if budget.get('gpu_workers') != 1:
        problems.append('one GPU worker')
    if not isinstance(c.get('gates'), dict):
        problems.append('the gate block is required')
    # The gate block is a declaration of what has to be true; this block names the files that prove
    # it. Without the second the first is a string, and a freeze that trusts a string is the defect
    # this configuration is here to close, so a config cannot omit it and still be frozen.
    evidence = c.get('acceptance_evidence') or {}
    for key, names in (('n8', ('package', 'acceptance', 'integrity_receipt')),
                       ('rehearsal', ('receipt_dir', 'manifest', 'run_dir'))):
        block = evidence.get(key)
        if not isinstance(block, dict):
            problems.append(f'acceptance_evidence.{key} must name the receipts a freeze has to read')
            continue
        missing = [name for name in names if not block.get(name)]
        if missing:
            problems.append(f'acceptance_evidence.{key} is missing {missing}')
        for name in names:
            value = str(block.get(name) or '')
            if value and not value.startswith(('reports/', 'runs/', '.runtime/')):
                problems.append(f'acceptance_evidence.{key}.{name} must be a project-relative path '
                                f'under reports/, runs/ or .runtime/, got {value!r}')
    if isinstance(evidence.get('n8'), dict) and \
            evidence['n8'].get('package') != c['gates'].get('n8_closure_accepted'):
        problems.append('gates.n8_closure_accepted and acceptance_evidence.n8.package name different '
                        'packages, so the declaration and the evidence have drifted apart')
    if not c.get('development_only'):
        recovery = evidence.get('recovery') or {}
        for name in ('receipt', 'config', 'run', 'snapshot'):
            value = recovery.get(name)
            if (not isinstance(value, str) or Path(value).is_absolute()
                    or '..' in Path(value).parts or not value.startswith(('reports/', 'plans/', '.runtime/'))):
                problems.append(f'acceptance_evidence.recovery.{name} must name a project receipt/input')
    rehearsal_evidence = evidence.get('rehearsal') or {}
    receipt_dir = str(rehearsal_evidence.get('receipt_dir') or '').rstrip('/')
    manifest = str(rehearsal_evidence.get('manifest') or '')
    if receipt_dir and manifest and not manifest.startswith(f'{receipt_dir}/'):
        problems.append('the rehearsal hash manifest must sit inside the receipt directory it lists')
    cell_cap = c['budget']['cell_active_hours_cap']
    if not isinstance(cell_cap, (int, float)) or not 0 < cell_cap <= 24:
        problems.append('the per-cell active-hours cap must be a positive number of hours')
    if cell_cap * max(1, computed['num_cells']) < c['budget']['estimated_active_hours']:
        problems.append(f'the {cell_cap} h cell cap cannot hold the '
                        f'{c["budget"]["estimated_active_hours"]} h estimate over '
                        f'{computed["num_cells"]} cells; the caps contradict each other')
    probe = c.get('recovery_probe')
    if probe is not None:
        if not isinstance(probe, dict) or not c.get('development_only'):
            problems.append('recovery_probe requires a development-only configuration')
        else:
            allowed = {f'eval9_{model}_{condition}'
                       for model in rehearsal['models'] if model.startswith('diffusion_')
                       for condition in rehearsal['conditions']}
            batch = probe.get('after_batch')
            if (probe.get('cell') not in allowed or type(batch) is not int
                    or not 1 <= batch < math.ceil(rehearsal['count_per_cell'] / 10)):
                problems.append('recovery_probe must stop a registered Diffusion cell before its last batch')
    if problems:
        raise ValueError('N9 configuration is not the frozen design: ' + '; '.join(problems))
    return c


def suggested_run(c: dict) -> str:
    """The run name this design asks to be frozen under: the matrix digest, before any outcome.

    A directory named after the 78-cell matrix it holds means two different freezes cannot land in one
    path and a report can be traced to the design that produced it. --preflight prints it; choosing a
    different path stays the operator's call.
    """
    return f"runs/n9_spatial_response_{matrix_digest(c, matrix(c))[:12]}"


def n9_seed(c: dict, model_id: str) -> int:
    """The optimizer seed a cell belongs to, for the operator table that groups rows by seed."""
    return model_of(c, model_id)['optimizer_seed']


def matrix(c: dict) -> list:
    """The 78 cells in frozen execution order: every model's home anchor first, then one condition
    at a time in the order the config lists, all six models per condition."""
    order = [row['id'] for row in c['conditions']]
    cells = []
    for condition in ['home'] + [name for name in order if name != 'home']:
        for model in c['models']:
            cells.append({'id': f'eval9_{model["id"]}_{condition}', 'model_id': model['id'],
                          'condition_id': condition, 'stage': condition})
    return cells


def condition_of(c: dict, name: str) -> dict:
    for row in c['conditions']:
        if row['id'] == name:
            return {'id': row['id'], 'kind': row['kind'],
                    'delta': [float(value) for value in row['delta']]}
    raise KeyError(name)


def model_of(c: dict, name: str) -> dict:
    for row in c['models']:
        if row['id'] == name:
            return row
    raise KeyError(name)


def processor_hashes(checkpoint: Path) -> dict:
    """Digests of the weights and of both processors, not just the model file.

    The identity of an evaluated policy is the checkpoint plus the normalisation it was loaded with:
    the same weights against a different preprocessor are a different policy, so hashing only
    model.safetensors would let a processor change pass as the same experiment.
    """
    checkpoint = Path(checkpoint)
    receipt = (resume_support.verified('checkpoint-v1:' + str(checkpoint.resolve()),
                                       list(checkpoint.glob('*.*')), lambda: verify_checkpoint(checkpoint))
               if (checkpoint / 'checkpoint.json').is_file() else verify_checkpoint(checkpoint))
    wanted = ('model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json',
              'config.json')
    return {name: receipt['files'][name] for name in wanted}


def cell_identity(c: dict, cell: dict, model: dict, condition: dict, identity: dict) -> dict:
    evaluator = EVALUATOR_ACT if model['policy'] == 'act' else EVALUATOR_DIFFUSION
    return {'protocol': PROTOCOL, 'cell': cell['id'], 'model_id': model['id'], 'mode': model['mode'],
            'checkpoint': model['checkpoint'], 'processors': identity['processors'],
            'condition': condition, 'seed_base': identity['seed_base'],
            'count': identity['count'], 'max_steps': c['evaluation']['max_steps'],
            'batch': model['batch'], 'evaluator': evaluator, 'code': identity['code'],
            'inference_seed_rule': c['evaluation']['inference_seed_rule']}


def cell_jobs(identity: dict, mode: str) -> list:
    """One job per reset, carrying the geometry in its own key."""
    jobs = []
    for seed in range(identity['seed_base'], identity['seed_base'] + identity['count']):
        job = {'variant': mode, 'condition': identity['condition'], 'seed': seed, 'repeat': 0,
               'inference_seed': 1000000 + seed,
               'checkpoint_hash': identity['processors']['model.safetensors'],
               'processor_hash': identity['processors']['policy_preprocessor.json'],
               'postprocessor_hash': identity['processors']['policy_postprocessor.json'],
               'protocol': identity['protocol'], 'evaluator': identity['evaluator'],
               'code_fingerprint': identity['code'], 'max_steps': identity['max_steps']}
        job['key'] = stable_key(JOB_SALT, identity['protocol'], identity['evaluator'],
                                identity['code'], mode, job['checkpoint_hash'],
                                job['processor_hash'], job['postprocessor_hash'],
                                identity['condition']['id'], identity['condition']['kind'],
                                [float(v) for v in identity['condition']['delta']], seed,
                                job['repeat'], job['inference_seed'], identity['max_steps'])
        jobs.append(job)
    return jobs


def batch_plan(jobs: list, size: int) -> list:
    """Frozen batch membership with slot indices, written before any rollout and never recomputed.

    Groups are contiguous runs of the reset-seed order, which is the grouping the design registers. A
    resume reads this table instead of regrouping whatever is missing, so a slot keeps its position in
    the batch that seeded the shared RNG stream.
    """
    return [{'batch': index // size + 1,
             'slots': [{'slot': slot, 'key': job['key'], 'seed': job['seed'],
                        'inference_seed': job['inference_seed']}
                       for slot, job in enumerate(jobs[index:index + size])]}
            for index in range(0, len(jobs), size)]


def formal_run(run, root=None) -> Path:
    """A formal N9 run lives directly under runs/ with the n9_ prefix, and nowhere else.

    `root` exists only so a test can build the same shape under a scratch directory; production calls
    pass nothing and get the project root, so the guard is not weakened for anyone who is not a test.
    """
    root = Path(root) if root is not None else ROOT
    run = inside(root, run)
    if run.parent != root / 'runs' or not run.name.startswith(FORMAL_PREFIXES):
        raise ValueError(f'formal N9 runs live at runs/n9_*: {run}')
    return run


def read_state(run: Path) -> dict:
    path = run / 'state.json'
    return read_json(path) if path.is_file() else {'used_seconds': 0.0, 'active_since': None,
                                                   'children': []}


def write_state(run: Path, state: dict) -> None:
    write_json(run / 'state.json', state, overwrite=True)


def coordinator_dead(state: dict) -> bool:
    """True only when the recorded coordinator identity is provably gone; unknown counts as alive."""
    owner = state.get('coordinator')
    return bool(owner) and owner.get('pid') is not None and not process_alive(owner)


def unaccounted_downtime(state: dict) -> float:
    """The idle span a later recovery still has to fold into `used_seconds`, or 0. when none."""
    since = state.get('active_since')
    return max(0., time.time() - since) if since and coordinator_dead(state) else 0.


def recover_dead_children(run: Path, state: dict) -> dict:
    """Retire only recorded, provably dead identities; never discard committed evidence."""
    children=state.get('children') or []
    if not children:return state
    if any(child.get('created') is None or process_alive(child) for child in children):
        raise Blocked(f'{run} still records live children or unverifiable identities: {children}')
    owner=state.get('coordinator')
    if owner and process_alive(owner):raise Blocked(f'{run} still has a live coordinator: {owner}')
    old=dict(state)
    if not state.get('active_since') and (run/'state.json').exists():
        state['used_seconds']=float(state.get('used_seconds') or 0.)+max(0.,time.time()-(run/'state.json').stat().st_mtime)
    stale=safe_json(run/'heartbeat.json')
    halted=stale.get('cell') or ''
    downtime=round(max(0., time.time()-old['active_since']), 3) if old.get('active_since') else 0.
    reconcile(state,{})
    state['children']=[];state['active_since']=None
    write_json(run/f'recovery_{uuid.uuid4().hex}.json',
               {'recovered_at':now(),'previous_state':old,'found_status':stale.get('status'),
                'found_halted_cell':halted or None,
                'found_progress':safe_json(run/halted/'progress.json') if halted else {},
                'downtime_charged_seconds':downtime,
                'action':'verified dead identities; charged unaccounted interval; the coordinator left '
                         'no terminal record, so it was stopped outside its own control',
                'committed_evidence_modified':False})
    write_state(run,state)
    return state


def budget_used(state: dict) -> float:
    """Accounted active hours. A coordinator that is provably gone is not accruing time; an
    unattributed clock keeps the conservative reading, and the interval it spans is still charged
    once by `recover_dead_children`."""
    used = float(state.get('used_seconds') or 0.)
    since = state.get('active_since')
    if not since or coordinator_dead(state): return used
    return used + max(0., time.time() - since)


# --------------------------------------------------------------------------- audits


def seed_windows(c: dict = None) -> dict:
    """Every reset window this project has registered, from configs and run manifests only.

    The plan forbids a large trace or weight scan here, and one is not needed: a window is claimed by
    the configuration that names it and by the manifest of the run that froze that configuration. Both
    are small JSON files. A window found in neither is not evidence of disuse, so this reports the
    sources it actually looked at rather than claiming a project-wide proof.
    """
    ranges = {}

    def claim(base, count, source, kind='evaluation'):
        try:
            base, count = int(base), int(count)
        except (TypeError, ValueError):
            return
        if base <= 0 or count <= 0 or count > 100000:
            return
        for seed in range(base, base + count):
            ranges.setdefault(seed, []).append(f'{source} ({kind})')

    for path in sorted((ROOT / 'configs').glob('*.json')):
        try:
            config = read_json(path)
        except (ValueError, OSError):
            continue
        name = f'configs/{path.name}'
        for key, kind in (('eval_seed_base', 'evaluation'), ('seed_base', 'evaluation')):
            if isinstance(config.get(key), int):
                claim(config[key], config.get('eval_count') or config.get('count'), name, kind)
        for stage in ('baseline', 'scan', 'mechanism', 'confirmation'):
            block = config.get(stage)
            if isinstance(block, dict) and isinstance(block.get('seed_base'), int):
                claim(block['seed_base'], block.get('count'), f'{name}:{stage}')
        for index, audit in enumerate(config.get('seed_audit') or []):
            if isinstance(audit, dict) and isinstance(audit.get('from'), int):
                for seed in range(audit['from'], int(audit.get('to', audit['from'])) + 1):
                    ranges.setdefault(seed, []).append(
                        f'{name}.seed_audit[{index}]: {audit.get("cell", "declared used")}')
        for key in ('candidate_seed_base', 'candidate_rehearsal_seed_base'):
            if isinstance(config.get(key), int):
                claim(config[key], config.get('count_per_cell') or 100, name)
    for manifest in sorted((ROOT / 'runs').glob('*/manifest.json')):
        try:
            data = read_json(manifest)
        except (ValueError, OSError):
            continue
        config = data.get('config') or {}
        name = f'runs/{manifest.parent.name}/manifest.json'
        if isinstance(config.get('eval_seed_base'), int):
            claim(config['eval_seed_base'], config.get('eval_count'), name)
        for stage in ('baseline', 'scan', 'mechanism', 'confirmation'):
            block = config.get(stage)
            if isinstance(block, dict) and isinstance(block.get('seed_base'), int):
                claim(block['seed_base'], block.get('count'), f'{name}:{stage}')
    # Expert-data provenance is the third source the design names. A demonstration collection records
    # one seed per episode in the bundle catalog, which is one small JSON file, not a trace scan.
    for bundle in sorted((ROOT / 'runs').glob('*/prepare/bundle.json')):
        try:
            catalog = (read_json(bundle).get('catalog') or {}).values()
        except (ValueError, OSError):
            continue
        for entry in catalog:
            if isinstance(entry, dict) and isinstance(entry.get('seed'), int):
                claim(entry['seed'], 1, f'runs/{bundle.parent.parent.name}/prepare/bundle.json',
                      'demonstration collection')
    return ranges


def audit_seeds(c: dict) -> dict:
    """SEED_AUDIT.json: is the proposed formal window free, and what was actually looked at?"""
    windows = seed_windows(c)
    formal = list(range(c['evaluation']['seed_base'],
                        c['evaluation']['seed_base'] + c['evaluation']['count_per_cell']))
    rehearsal = list(range(c['rehearsal']['seed_base'],
                           c['rehearsal']['seed_base'] + c['rehearsal']['count_per_cell']))
    hits = {seed: windows[seed] for seed in formal + rehearsal if seed in windows}
    payload = {'generated': now(), 'protocol': PROTOCOL,
               'formal_window': [formal[0], formal[-1]], 'rehearsal_window': [rehearsal[0], rehearsal[-1]],
               'formal_seeds_claimed': sum(1 for seed in formal if seed in windows),
               'rehearsal_seeds_claimed': sum(1 for seed in rehearsal if seed in windows),
               'claims': {str(seed): sorted(set(hits[seed])) for seed in sorted(hits)},
               'verdict': 'FREE_AS_FAR_AS_THE_SOURCES_SHOW' if not hits else 'WINDOW_IN_USE',
               'selected_window': formal if not hits else None,
               'sources_examined': {'configs': len(list((ROOT / 'configs').glob('*.json'))),
                                    'run_manifests': len(list((ROOT / 'runs').glob('*/manifest.json'))),
                                    'demonstration_bundles': len(list((ROOT / 'runs').glob('*/prepare/bundle.json')))},
               'limits': 'a seed is judged used only where a config, a frozen run manifest, or a '
                         'demonstration bundle records it. Nothing here opens traces or weights, per '
                         'the plan, so an undocumented earlier use would not appear; the audit is '
                         'therefore a named-source check, not a proof of disuse. If the window is '
                         'claimed, the next contiguous unused range must be chosen and recorded before '
                         'the freeze, never after an outcome.'}
    return payload


def audit_support(c: dict) -> dict:
    """Verify actual training membership and read initial geometry from its source trajectories."""
    import numpy as np

    bundle_path = inside(ROOT, c['bundle'])
    bundle = read_json(bundle_path)
    split_path = inside(ROOT, c['frozen_manifest'])
    split = read_json(split_path)
    ids = split.get('arms', {}).get('b_' + c['data_arm'])
    if not ids or len(ids) != 24 or len(set(ids)) != len(ids):
        raise Blocked('training support: expected 24 unique frozen d24 members')
    bundle_hash = file_hash(bundle_path)
    files = {str(bundle_path.relative_to(ROOT)): bundle_hash,
             str(split_path.relative_to(ROOT)): file_hash(split_path)}
    models = []
    for model in c['models']:
        path = inside(ROOT, Path(model['provenance_run']) / model['provenance_node'] / 'manifest.json')
        manifest = read_json(path)
        if manifest.get('ids') != ids or manifest.get('bundle_hash') != bundle_hash:
            raise Blocked(f'training support: {model["id"]} training members or bundle differ')
        if set(ids) & set(manifest.get('validation_ids', [])):
            raise Blocked(f'training support: {model["id"]} train/validation overlap')
        receipt_path = inside(ROOT, model['checkpoint']) / 'checkpoint.json'
        if read_json(receipt_path).get('identity_hash') != digest(manifest):
            raise Blocked(f'training support: {model["id"]} checkpoint does not bind its training manifest')
        files[str(receipt_path.relative_to(ROOT))] = file_hash(receipt_path)
        files[str(path.relative_to(ROOT))] = file_hash(path)
        models.append({'model_id': model['id'], 'manifest': str(path.relative_to(ROOT)),
                       'training_ids': ids, 'validation_ids': manifest.get('validation_ids', [])})
    dataset_path = inside(ROOT, bundle['dataset'])
    if file_hash(dataset_path) != bundle['dataset_hash']:
        raise Blocked('training support: dataset hash changed')
    files[str(dataset_path.relative_to(ROOT))] = bundle['dataset_hash']
    dataset = read_json(dataset_path)
    rows = dataset['episodes']
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows) or dataset.get('source') != 'simulation_expert':
        raise Blocked('training support: duplicate source IDs or wrong source')
    geometry = []
    for member in ids:
        row, cached = by_id.get(member), bundle.get('catalog', {}).get(member)
        if not row or not cached or member not in bundle.get('train_ids', []):
            raise Blocked(f'training support: missing training source {member}')
        if (row.get('split') != 'train' or row.get('cell') != 'home'
                or cached.get('source_sha256') != row.get('sha256')):
            raise Blocked(f'training support: source membership differs for {member}')
        path = inside(ROOT, row['path'])
        actual = file_hash(path)
        if actual != row['sha256']:
            raise Blocked(f'training support: source hash changed for {member}')
        files[str(path.relative_to(ROOT))] = actual
        with np.load(path, allow_pickle=False) as arrays:
            sample = {key: np.asarray(arrays[key][0]) for key in
                      ('block_xy', 'target_xy', 'block_yaw', 'target_yaw')}
        if any(not np.isfinite(value).all() for value in sample.values()) or any(
                sample[key].shape != (2,) for key in ('block_xy', 'target_xy')):
            raise Blocked(f'training support: invalid initial geometry for {member}')
        geometry.append({'id': member, 'seed': row['seed'], 'cell': row['cell'],
                         **{key: value.tolist() for key, value in sample.items()}})
    block = np.asarray([row['block_xy'] for row in geometry])
    target = np.asarray([row['target_xy'] for row in geometry])
    return {'schema': 'n9-training-support-v2', 'generated': now(), 'verdict': 'PASS',
            'bundle': c['bundle'], 'bundle_hash': bundle_hash, 'dataset_hash': bundle['dataset_hash'],
            'frozen_member_split': c['frozen_manifest'], 'arm_label': c['data_arm'],
            'shared_across_policy_families': True, 'training_ids': ids, 'models': models,
            'initial_geometry': geometry, 'files': files,
            'empirical_support': {'block_xy_min_m': block.min(0).tolist(),
                                  'block_xy_max_m': block.max(0).tolist(),
                                  'target_xy_unique_m': np.unique(target, axis=0).tolist()},
            'limits': 'Initial geometry of the 24 recorded demonstrations, not a joint distribution '
                      'or reachability certificate. A shifted object is not automatically outside '
                      'or inside training support. Validation membership differs by recipe.'}


def check_support_evidence(recorded: dict) -> None:
    if not isinstance(recorded, dict) or recorded.get('schema') != 'n9-training-support-v2' \
            or recorded.get('verdict') != 'PASS' or not recorded.get('files'):
        raise Blocked('training support: no verified source evidence in the freeze; re-freeze')
    for path, expected in recorded['files'].items():
        if file_hash(inside(ROOT, path)) != expected:
            raise Blocked(f'training support: {path} changed since the freeze')


def _open_env():
    """A PushT environment with no policy and no GPU: geometry checks need the simulator, not a model."""
    from spatial.core import source_files
    import mujoco
    import numpy as np
    check_runtime()
    paths = source_files()
    sys.path.insert(0, str(paths['env_source']))
    from env_gym_ee import PushT
    from helper import t_region_coverage
    return PushT(str(paths['xml']), max_steps=10), mujoco, np, t_region_coverage, paths['xml']


def geometry_checks(catalog: dict, tolerance: float = 1e-6) -> list:
    """Reset-level contract, run on the simulator but with no policy in the loop.

    Each check returns a record with a `pass` field that is computed from measured quantities, never
    asserted, and the raw numbers beside it so a reader can disagree with the tolerance instead of
    with the conclusion.
    """
    env, mujoco, np, coverage, xml = _open_env()
    home = catalog['home']
    seed = 91000
    records = []
    try:
        def state_after(condition, reset_seed=seed):
            env.target_xy = None
            env.reset(seed=reset_seed)
            delta = np.asarray(condition['delta'], dtype=float)
            if condition['kind'] in ('target', 'joint'):
                env.model.body_pos[env.sign_body, :2] = env.sign_home_xy + delta
            if condition['kind'] in ('object', 'joint'):
                env.data.qpos[env.t_qpos_adr:env.t_qpos_adr + 2] += delta
            mujoco.mj_forward(env.model, env.data)
            block = env.model.body('T_block').id
            return {'block_xy': env.data.xpos[block, :2].astype(float).copy(),
                    'target_xy': env.data.xpos[env.sign_body, :2].astype(float).copy(),
                    'body_pos': env.model.body_pos[env.sign_body, :2].astype(float).copy(),
                    'qpos': np.array(env.data.qpos[env.t_qpos_adr:env.t_qpos_adr + 2], dtype=float),
                    'ee_xy': env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY,
                                                             'Fixed_Jaw'), :2].astype(float).copy(),
                    'block_yaw': float(np.arctan2(env.data.xmat[block, 3], env.data.xmat[block, 0])),
                    'target_yaw': float(np.arctan2(env.data.xmat[env.sign_body, 3],
                                                   env.data.xmat[env.sign_body, 0])),
                    'coverage': float(coverage(env.model, env.data))}

        base = state_after(home)
        for name, condition in sorted(catalog.items()):
            if name == 'home':
                continue
            moved = state_after(condition)
            delta = [float(v) for v in condition['delta']]
            shift = np.array(delta)
            record = {'condition': name, 'kind': condition['kind'], 'delta': delta,
                      'seed': seed, 'xml': str(xml),
                      'target_moved_by': (moved['target_xy'] - base['target_xy']).tolist(),
                      'block_moved_by': (moved['block_xy'] - base['block_xy']).tolist(),
                      'relative_block_to_target_base': (base['block_xy'] - base['target_xy']).tolist(),
                      'relative_block_to_target_moved':
                          (moved['block_xy'] - moved['target_xy']).tolist(),
                      'yaw_error_base_deg': yaw_error(base['block_yaw'], base['target_yaw']),
                      'yaw_error_moved_deg': yaw_error(moved['block_yaw'], moved['target_yaw']),
                      'ee_base_xy': base['ee_xy'].tolist(), 'ee_moved_xy': moved['ee_xy'].tolist(),
                      'tolerance_m': tolerance}
            if condition['kind'] == 'joint':
                record['target_exact'] = bool(np.allclose(moved['target_xy'] - base['target_xy'],
                                                          shift, atol=tolerance))
                record['block_exact'] = bool(np.allclose(moved['block_xy'] - base['block_xy'],
                                                         shift, atol=tolerance))
                record['relative_preserved'] = bool(np.allclose(
                    moved['block_xy'] - moved['target_xy'], base['block_xy'] - base['target_xy'],
                    atol=tolerance))
                record['yaw_preserved'] = abs(record['yaw_error_moved_deg'] -
                                              record['yaw_error_base_deg']) <= 1e-6
                record['robot_and_coverage_untouched'] = bool(
                    np.allclose(moved['ee_xy'], base['ee_xy'], atol=tolerance))
            else:
                record['target_exact'] = bool(np.allclose(moved['target_xy'] - base['target_xy'],
                                                          shift, atol=tolerance))
                record['block_untouched'] = bool(np.allclose(moved['block_xy'], base['block_xy'],
                                                             atol=tolerance))
                record['robot_and_coverage_untouched'] = bool(
                    np.allclose(moved['ee_xy'], base['ee_xy'], atol=tolerance))
            record['finite'] = bool(np.isfinite(moved['block_xy']).all()
                                    and np.isfinite(moved['target_xy']).all())
            record['in_envelope'] = bool(np.linalg.norm(shift) <= 0.15)
            record['pass'] = all(flag for key, flag in record.items()
                                 if key in ('target_exact', 'block_exact', 'block_untouched',
                                            'relative_preserved', 'yaw_preserved',
                                            'robot_and_coverage_untouched', 'finite', 'in_envelope'))
            records.append(record)

        restoration = {'seed': seed, 'sequence': 'shifted -> home -> shifted'}
        first = state_after(catalog['joint_x_p020'])
        back_home = state_after(home)
        second = state_after(catalog['joint_x_p020'])
        restoration['home_restores_body_pos'] = bool(
            np.allclose(back_home['body_pos'], base['body_pos'], atol=1e-9))
        restoration['home_restores_qpos'] = bool(
            np.allclose(back_home['qpos'], base['qpos'], atol=1e-9))
        restoration['shifted_again_matches_first'] = bool(
            np.allclose(second['block_xy'], first['block_xy'], atol=1e-9)
            and np.allclose(second['target_xy'], first['target_xy'], atol=1e-9))
        restoration['body_pos_after_shift'] = first['body_pos'].tolist()
        restoration['body_pos_after_home'] = back_home['body_pos'].tolist()
        restoration['pass'] = all(restoration[key] for key in ('home_restores_body_pos',
                                                              'home_restores_qpos',
                                                              'shifted_again_matches_first'))
        records.append(restoration)
    finally:
        env.close()
    return records


def audit_geometry(c: dict) -> dict:
    catalog = {row['id']: {'kind': row['kind'], 'delta': [float(v) for v in row['delta']]}
               for row in c['conditions']}
    records = geometry_checks(catalog)
    failed = [record['condition'] for record in records if not record.get('pass')]
    return {'generated': now(), 'tolerance_m': 1e-6, 'seed_used_for_every_check':
            c['evaluation']['seed_base'], 'checks': records, 'failures': failed,
            'verdict': 'PASS' if not failed else 'FAIL',
            'predicate_agreement': {
                'registered': 'distance <= 0.015 m and yaw error <= 5 degrees',
                'environment': 'work/pushT-so100/src/env_gym_ee.py terminates on check_xy_pose_match '
                               'with pos_tol 0.015 and yaw_tol_deg 5.0 between T_sign_anchor and '
                               'T_block_anchor, and the rollout raises if the two predicates ever '
                               'disagree',
                'audited_at': 'spatial.backend.RealBackend.episode and n6c BatchRollout.rollout both '
                              'compare their recomputed predicate against the terminated flag every '
                              'step, so a drift fails the rollout rather than passing unnoticed'},
            'limits': 'a feasibility envelope of 0.15 m in the implementation is not a reachability '
                      'certificate, and no workspace bound is claimed here. These checks measure where '
                      'the target and block come to rest for one fixed reset seed; they do not say the '
                      'robot can reach the pose. A condition that is geometrically exact but '
                      'unreachable is reported as unresolved task feasibility, not as policy failure.'}


def checkpoint_audit(c: dict) -> dict:
    out = {}
    for model in c['models']:
        path = inside(ROOT, model['checkpoint'])
        if not path.is_dir():
            raise Blocked(f'{model["id"]}: checkpoint directory is absent: {model["checkpoint"]}')
        receipt = verify_checkpoint(path)
        out[model['id']] = {'checkpoint': model['checkpoint'], 'step': receipt['step'],
                            'identity_hash': receipt['identity_hash'],
                            'processors': processor_hashes(path),
                            'files': {name: digest for name, digest in sorted(receipt['files'].items())}}
        if receipt['step'] != model['updates']:
            raise Blocked(f'{model["id"]}: checkpoint step {receipt["step"]} != registered '
                          f'{model["updates"]}')
    return out


def disk_estimate(c: dict, cells: int, episodes: int) -> dict:
    """Cost from measured per-record bytes, never from an invented storage number."""
    anchors = c.get('disk_anchors') or {}
    measured = {}
    for label, node in (('act', anchors.get('act_eval_node')),
                        ('diffusion', anchors.get('diffusion_eval_node'))):
        if not node:
            continue
        directory = inside(ROOT, node)
        traces = sorted((directory / 'traces').glob('*.npz'))
        records = sorted((directory / 'episodes').glob('*.json'))
        if not traces or not records:
            raise Blocked(f'disk anchor {node} holds no traces or episodes to measure')
        measured[label] = {'node': node, 'traces': len(traces), 'records': len(records),
                           'bytes_per_trace': round(sum(p.stat().st_size for p in traces) / len(traces)),
                           'bytes_per_record': round(sum(p.stat().st_size for p in records) / len(records))}
    if len(measured) < 2:
        raise Blocked('both disk anchors must be present to estimate storage from measurement')
    trace_bytes = sum(value['bytes_per_trace'] for value in measured.values()) / len(measured)
    record_bytes = sum(value['bytes_per_record'] for value in measured.values()) / len(measured)
    per_episode = trace_bytes + record_bytes
    reserve = float(anchors.get('reserve_factor', 1.2))
    total = per_episode * episodes * reserve
    free = shutil_free_bytes()
    return {'method': 'mean of the two anchor nodes\' measured per-episode bytes, times the cell '
                      'count, times the declared reserve factor',
            'anchors': measured, 'episodes': episodes, 'reserve_factor': reserve,
            'bytes_needed': int(total), 'gib_needed': round(total / 1024 ** 3, 2),
            'free_bytes': free, 'free_gib': round(free / 1024 ** 3, 2),
            'fits': free >= total}


def shutil_free_bytes() -> int:
    import shutil
    return shutil.disk_usage(ROOT).free


def matrix_digest(c: dict, cells: list) -> str:
    return digest([{'cell': cell['id'], 'model': cell['model_id'], 'condition': condition_of(c, cell['condition_id'])}
                   for cell in cells])


# --------------------------------------------------------------------------- acceptance evidence
#
# Everything in this section exists because a directory is not an acceptance and a string is not a
# receipt. `reports/post_n8_closure_v2_20260921` would sit happily on disk with an ACCEPTANCE.json
# saying nothing of the sort, and `gates.rehearsal` in the config once read "NOT RUN" while the
# rehearsal had already finished. The freeze now reads the documents, re-hashes them, re-derives the
# four rehearsal cell gates from their own identity receipts, and refuses when the two disagree.


def receipt_bundle(receipt_dir: Path, manifest_name='SHA256.txt') -> dict:
    """Re-hash a receipt bundle against the manifest it shipped with.

    A `PASS` line is one keystroke from being true again, so every file the manifest names is hashed
    and compared here. Files present but unlisted are reported too: an extra file in an evidence
    directory is exactly as much of a finding as a changed one.
    """
    manifest = receipt_dir / manifest_name
    if not manifest.is_file():
        raise Blocked(f'{manifest} is absent: the receipt bundle cannot be verified without its '
                      f'manifest of hashes')
    listed = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            listed[parts[1]] = parts[0]
    if not listed:
        raise Blocked(f'{manifest} names no receipts: nothing to verify')
    checked, mismatched, missing = {}, [], []
    for name, expected in sorted(listed.items()):
        path = inside(ROOT, receipt_dir / name)
        if not path.is_file():
            missing.append(name)
            continue
        actual = file_hash(path)
        if actual != expected:
            mismatched.append({'file': name, 'manifest': expected, 'on_disk': actual})
        checked[name] = actual
    unlisted = sorted(str(p.relative_to(receipt_dir)).replace('\\', '/')
                      for p in receipt_dir.iterdir()
                      if p.is_file() and p.name not in listed and p.name != manifest_name)
    return {'manifest': manifest_name, 'receipts': len(listed), 'verified': len(checked),
            'hashes': checked, 'mismatched': mismatched, 'missing': missing, 'unlisted': unlisted,
            'pass': not mismatched and not missing}


def verify_n8_acceptance(c: dict) -> dict:
    """Validate the closure package the config points at, and derive a verdict from its contents.

    There is no `verdict` field in ACCEPTANCE.json, and inventing one would only move the trust
    problem into a different string. Instead each recorded fact is read and cross-checked against the
    integrity receipt it is supposed to rest on, and the verdict below is computed from those checks.
    """
    declared = c['acceptance_evidence']['n8']
    package = inside(ROOT, declared['package'])
    if not package.is_dir():
        raise Blocked(f'the N8 closure package declared by the config is absent: {package}')
    if str(inside(ROOT, c['gates']['n8_closure_accepted'])) != str(package):
        raise Blocked(f'the config names two different closure packages: gates says '
                      f'{c["gates"]["n8_closure_accepted"]!r}, acceptance_evidence says '
                      f'{declared["package"]!r}')
    acceptance_path = inside(ROOT, declared['acceptance'])
    receipt_path = inside(ROOT, declared['integrity_receipt'])
    for path in (acceptance_path, receipt_path):
        if not path.is_file():
            raise Blocked(f'the N8 acceptance evidence named {path} which is not a file')
    acceptance = read_json(acceptance_path)
    integrity = read_json(receipt_path)
    checks = []

    def check(name, ok, detail=''):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})
        return ok

    missing_keys = [key for key in ('gate', 'generated', 'record_audit', 'primary_numbers_reconciled',
                                    'corrections_applied') if key not in acceptance]
    check('acceptance_schema', not missing_keys, f'missing {missing_keys}')
    check('integrity_schema', not [key for key in ('verdict', 'blockers', 'generated', 'record_audit',
                                                   'checkpoint_audit', 'eval_nodes',
                                                   'episodes_committed') if key not in integrity],
          f'missing {[key for key in ("verdict", "blockers", "generated", "record_audit", "checkpoint_audit", "eval_nodes", "episodes_committed") if key not in integrity]}')
    check('integrity_verdict', integrity.get('verdict') == 'PASS', repr(integrity.get('verdict')))
    check('integrity_no_blockers', not integrity.get('blockers'), str(integrity.get('blockers')))
    audit = acceptance.get('record_audit') or {}
    check('coverage_full', audit.get('coverage') == 'full', repr(audit.get('coverage')))
    per_node = audit.get('per_node') or {}
    check('every_node_fully_verified',
          per_node and audit.get('eval_nodes_fully_verified') == len(per_node) == integrity.get('eval_nodes'),
          f'{audit.get("eval_nodes_fully_verified")} verified of {len(per_node)} nodes, receipt says '
          f'{integrity.get("eval_nodes")}')
    check('per_node_agrees_with_receipt', per_node == (integrity.get('record_audit') or {}).get('per_node'),
          'the acceptance and the integrity receipt describe different nodes')
    check('numbers_reconciled', acceptance.get('primary_numbers_reconciled', {}).get('differences') == [],
          str(acceptance.get('primary_numbers_reconciled', {}).get('differences')))
    check('receipt_referenced', 'INTEGRITY_RECEIPT.json' in str(
        acceptance.get('corrections_applied', {}).get('R3_integrity', '')),
        'the acceptance does not name the integrity receipt it rests on')
    check('receipt_dated_no_later', str(acceptance.get('generated', ''))[:19] >= str(
        integrity.get('generated', ''))[:19],
        f'acceptance {acceptance.get("generated")} vs receipt {integrity.get("generated")}')
    records = sum(int(str(value).split('(')[1].split('record')[0].strip())
                  for value in per_node.values() if '(' in str(value))
    check('episode_count_matches_receipt', records == integrity.get('episodes_committed'),
          f'{records} per-node records vs {integrity.get("episodes_committed")} committed')
    # The point of a closure acceptance is that it covers what N9 is about to evaluate.
    verified_dirs = set((integrity.get('checkpoint_audit') or {}).get('directories') or [])
    covered, other = [], []
    for model in c['models']:
        node, step = Path(model['checkpoint']).parts[-3], Path(model['checkpoint']).parts[-1]
        target = f'{node}/{step}'
        (covered if target in verified_dirs else other).append(model['id'])
    provenance = c['acceptance_evidence'].get('checkpoint_provenance') or {}
    check('n8_checkpoints_covered', len(covered) >= 4,
          f'the receipt names {len(covered)} of the six checkpoints; the rest must be provenance-'
          f'checked elsewhere: {other}')
    outside = []
    for run_dir, note in sorted(provenance.items()):
        terminal = inside(ROOT, run_dir) / 'terminal.json'
        ok = terminal.is_file() and read_json(terminal).get('status') == 'COMPLETE'
        check(f'provenance_{Path(run_dir).name}', ok, f'{note} — {terminal}')
        if not ok:
            outside.append(run_dir)
    verdict = 'ACCEPTED' if all(row['pass'] for row in checks) else 'NOT_ACCEPTED'
    failed = [row['name'] for row in checks if not row['pass']]
    if failed:
        raise Blocked(f'the N8 closure package at {declared["package"]} does not amount to an '
                      f'accepted closure for this matrix; failed checks: {failed}. Fix the closure or '
                      f'point the config at the package that does: '
                      + '; '.join(row['detail'] for row in checks if not row['pass']))
    return {'package': declared['package'], 'verdict': verdict, 'checks': checks,
            'gate': acceptance.get('gate'), 'generated': acceptance.get('generated'),
            'coverage': audit.get('coverage'), 'nodes': len(per_node), 'records': records,
            'checkpoints_covered_by_receipt': covered, 'checkpoints_from_other_provenance': other,
            'limits': (acceptance.get('what_this_package_still_is_not') or [])
                      + (audit.get('not_verified') or []),
            'files': {declared['acceptance']: file_hash(acceptance_path),
                      declared['integrity_receipt']: file_hash(receipt_path)}}


def verify_rehearsal_acceptance(c: dict, checkpoints: dict) -> dict:
    """Bind the rehearsal gate to the four cells the design registered, re-derived from receipts.

    Each cell's `jobs_hash` is recomputed from that cell's own identity receipt through the same
    `cell_jobs` the rollout used, so a pasted verdict cannot pass: the hash only matches if the gate
    belongs to the ten jobs that identity describes. The identity is then required to agree with the
    current config and with the checkpoints on disk, which is what makes it evidence about *this*
    pipeline rather than about some run that once happened.
    """
    declared = c['acceptance_evidence']['rehearsal']
    receipts = inside(ROOT, declared['receipt_dir'])
    if not receipts.is_dir():
        raise Blocked(f'the rehearsal receipt directory is absent: {receipts}')
    bundle = receipt_bundle(receipts, Path(declared['manifest']).name)
    if not bundle['pass']:
        raise Blocked(f'the rehearsal receipt bundle no longer hashes to its own manifest: '
                      f'mismatched {bundle["mismatched"]} missing {bundle["missing"]}')
    view = rehearsal_view(c)
    expected = {cell['id']: cell for cell in matrix(view)}
    want_processors = {model['id']: checkpoints[model['id']]['processors'] for model in view['models']}
    cells, problems = {}, []
    for cell_id, cell in sorted(expected.items()):
        for suffix in ('identity', 'gate'):
            if f'{cell_id}.{suffix}.json' not in bundle['hashes']:
                problems.append(f'{cell_id}: no {suffix} receipt in the bundle')
        if problems:
            continue
        identity = read_json(receipts / f'{cell_id}.identity.json')
        gate = read_json(receipts / f'{cell_id}.gate.json')
        model = model_of(view, cell['model_id'])
        condition = condition_of(c, cell['condition_id'])
        intent = {'protocol': PROTOCOL, 'cell': cell_id, 'model_id': cell['model_id'],
                  'mode': model['mode'], 'checkpoint': model['checkpoint'], 'count': 0,
                  'seed_base': view['evaluation']['seed_base'],
                  'max_steps': view['evaluation']['max_steps'], 'batch': model['batch'],
                  'evaluator': EVALUATOR_ACT if model['policy'] == 'act' else EVALUATOR_DIFFUSION,
                  'inference_seed_rule': view['evaluation']['inference_seed_rule'],
                  'condition': condition}
        drift = {key: (identity.get(key), value) for key, value in intent.items()
                 if key != 'count' and identity.get(key) != value}
        if identity.get('count') != view['evaluation']['count_per_cell']:
            drift['count'] = (identity.get('count'), view['evaluation']['count_per_cell'])
        if identity.get('code') != code_fingerprint():
            drift['code'] = ('the rollout code changed since the rehearsal', 'see source manifest')
        if identity.get('processors') != want_processors[cell['model_id']]:
            drift['processors'] = ('the checkpoint or its processors changed since the rehearsal',
                                   're-rehearse after re-verifying them')
        jobs = cell_jobs(identity, identity['mode'])
        jobs_hash = digest(jobs)
        rows = {'verdict': gate.get('verdict'), 'errors': gate.get('errors'),
                'unexpected': gate.get('unexpected'), 'observed': gate.get('observed'),
                'expected': gate.get('expected'), 'jobs_hash': gate.get('jobs_hash')}
        if (drift or jobs_hash != gate.get('jobs_hash') or rows['verdict'] != 'PASS'
                or rows['errors'] or rows['unexpected']
                or rows['observed'] != rows['expected'] or rows['expected'] != identity['count']
                or gate.get('protocol') != PROTOCOL or gate.get('cell') != cell_id
                or gate.get('model_id') != cell['model_id']
                or gate.get('checkpoint') != model['checkpoint']):
            problems.append(f'{cell_id}: identity drift {drift}, gate {rows}, recomputed jobs_hash '
                            f'{jobs_hash}')
        cells[cell_id] = {'condition': cell['condition_id'], 'model_id': cell['model_id'],
                          'episodes': identity['count'], 'jobs_hash': jobs_hash,
                          'verdict': rows['verdict'], 'successes': gate.get('successes'),
                          'valid': gate.get('valid'),
                          'receipt_hashes': {f'{cell_id}.identity.json': bundle['hashes'][f'{cell_id}.identity.json'],
                                             f'{cell_id}.gate.json': bundle['hashes'][f'{cell_id}.gate.json']}}
    if problems:
        raise Blocked('the rehearsal receipts do not accept this pipeline: ' + ' | '.join(problems)
                      + '. The receipts are not edited to clear this: re-run the development rehearsal '
                        'under the current code and publish a new receipt bundle.')
    return {'receipt_dir': declared['receipt_dir'], 'authorized_by': declared.get('authorized_by'),
            'verdict': 'PASS', 'cells_expected': len(expected), 'cells_accepted': len(cells),
            'episodes': sum(row['episodes'] for row in cells.values()),
            'seed_window': [view['evaluation']['seed_base'],
                            view['evaluation']['seed_base'] + view['evaluation']['count_per_cell'] - 1],
            'bundle_verified': bundle['verified'], 'unlisted_files': bundle['unlisted'],
            'cells': cells,
            'files': {declared['manifest']: file_hash(inside(ROOT, declared['manifest']))},
            'excluded_from_formal_results': True}


def acceptance_evidence(c: dict, checkpoints: dict) -> dict:
    """The two acceptances a freeze must stand on, as one block with the hashes that produced them."""
    n8 = verify_n8_acceptance(c)
    rehearsal = verify_rehearsal_acceptance(c, checkpoints)
    return {'schema': 'n9-acceptance-evidence-v1', 'verified_at': now(), 'verdict': 'PASS',
            'n8_closure': n8, 'rehearsal': rehearsal,
            'note': 'Written by --freeze from the documents on disk, not from the config gate text. '
                    '--launch and a resume re-read the same files and re-derive the same verdicts, '
                    'then compare every hash against this record.'}


def check_acceptance_evidence(recorded: dict, c: dict, checkpoints: dict) -> dict:
    """Re-derive the acceptance at launch and refuse on any drift from what the freeze recorded."""
    if not isinstance(recorded, dict) or recorded.get('schema') != 'n9-acceptance-evidence-v1':
        raise Blocked('the freeze carries no acceptance-evidence block, so nothing in it has been '
                      'verified against a receipt. Re-freeze the matrix under the current runner.')
    # The bytes first: an edited receipt is the case this ordering exists for, and reporting it as a
    # failed semantic check would send an operator looking in the wrong place.
    for section in ('n8_closure', 'rehearsal'):
        for path, frozen_hash in sorted(recorded.get(section, {}).get('files', {}).items()):
            current = file_hash(inside(ROOT, path))
            if current != frozen_hash:
                raise Blocked(f'the acceptance receipt {path} changed since the freeze: {frozen_hash} '
                              f'is now {current}')
    fresh = acceptance_evidence(c, checkpoints)
    if recorded.get('n8_closure', {}).get('verdict') != fresh['n8_closure']['verdict']:
        raise Blocked('the N8 closure no longer reports the verdict the freeze recorded')
    for key in ('cells_accepted', 'cells_expected', 'episodes', 'verdict'):
        if recorded['rehearsal'].get(key) != fresh['rehearsal'].get(key):
            raise Blocked(f'the rehearsal acceptance no longer matches the freeze on {key}: '
                          f'{recorded["rehearsal"].get(key)!r} is now {fresh["rehearsal"].get(key)!r}')
    if {name: cell['jobs_hash'] for name, cell in recorded['rehearsal']['cells'].items()} != \
            {name: cell['jobs_hash'] for name, cell in fresh['rehearsal']['cells'].items()}:
        raise Blocked('the rehearsal cell job tables no longer reproduce from the receipts: the code '
                      'or the geometry behind them changed, so the rehearsal no longer evidences this '
                      'matrix')
    return fresh


# --------------------------------------------------------------------------- N9 source manifest
#
# `code_fingerprint` predates N9 and covers src/**.py plus scripts/*.ps1, which is not one line of the
# N9 coordinator: the 1,200-line runner that builds every job key and writes every record sits in
# scripts/*.py and was never hashed by anything. This walks the imports instead of guessing at a file
# list, so a new helper cannot join the runtime and go unrecorded, and it separates the report code
# because re-writing a sentence about a result must not invalidate the evidence of how it was made.


def project_module_table() -> dict:
    """Dotted name -> project-relative path, for the two roots this project owns as importables."""
    table = {}
    for path in sorted((ROOT / 'src').rglob('*.py')):
        dotted = path.relative_to(ROOT / 'src').with_suffix('').as_posix().replace('/', '.')
        if dotted.endswith('.__init__'):
            dotted = dotted[:-len('.__init__')]
        if dotted:
            table[dotted] = path.relative_to(ROOT).as_posix()
    for path in sorted((ROOT / 'scripts').glob('*.py')):
        table[path.stem] = path.relative_to(ROOT).as_posix()
    return table


def _project_module(dotted: str, table: dict):
    """The project-owned module a dotted name refers to, or None for anything outside them.

    A package import resolves to its `__init__`, and `from spatial.core import digest` resolves
    through `spatial.core`; anything that matches neither is numpy, lerobot or the environment, which
    this manifest does not claim to cover.
    """
    if dotted in table:
        return dotted
    parts = dotted.split('.')
    for cut in range(len(parts) - 1, 0, -1):
        if '.'.join(parts[:cut]) in table:
            return '.'.join(parts[:cut])
    return None


def _imported_targets(current: str, node, table: dict) -> list:
    base = current.split('.')[:-1]
    if isinstance(node, ast.Import):
        names, relative = [alias.name for alias in node.names], 0
    elif isinstance(node, ast.ImportFrom):
        names, relative = [node.module or ''], getattr(node, 'level', 0) or 0
        if relative:
            if relative - 1 > len(base):
                return []
            base = base[:len(base) - (relative - 1)]
    else:
        return []
    found = []
    for name in names:
        candidates = ['.'.join(base + [name])] if relative else [name, '.'.join(base + [name])]
        for dotted in candidates:
            target = _project_module(dotted, table)
            if target:
                found.append(target)
                break
    return found


def import_closure(entry: str, table: dict = None) -> list:
    """Every project-owned module reachable from one entry point, following local imports."""
    table = table or project_module_table()
    if entry not in table:
        raise Blocked(f'{entry} is not an importable module of this project: nothing to trace')
    seen, queue = {entry}, [entry]
    while queue:
        current = queue.pop(0)
        path = inside(ROOT, table[current])
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            for target in _imported_targets(current, node, table):
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
    return sorted(table[name] for name in seen)



def n9_source_manifest() -> dict:
    runtime = sorted(set(import_closure(N9_RUNTIME_ENTRY) + import_closure('n9_operations')
                         + ['operations/n9/entry.ps1']))
    report = import_closure(N9_REPORT_ENTRY)
    report_only = [path for path in report if path not in runtime]
    return {'schema': 'n9-source-manifest-v1', 'generated': now(),
            'entries': {'runtime': N9_RUNTIME_ENTRY, 'report': N9_REPORT_ENTRY},
            'runtime': {path: file_hash(inside(ROOT, path)) for path in runtime},
            'report_only': {path: file_hash(inside(ROOT, path)) for path in report_only},
            'separation': 'runtime covers every project module the coordinator can import, so it '
                          'invalidates rollout evidence when it changes; report_only covers aggregation '
                          'and prose that cannot reach a committed record, so it does not.'}


def check_source_manifest(recorded: dict) -> dict:
    """Refuse on runtime drift; a report-only change is recorded, not fatal."""
    if not isinstance(recorded, dict) or recorded.get('schema') != 'n9-source-manifest-v1':
        raise Blocked('the freeze carries no N9 source manifest, so the coordinator that wrote it is '
                      'unrecorded. Re-freeze the matrix under the current runner.')
    fresh = n9_source_manifest()
    drift = []
    for path, frozen_hash in sorted(recorded['runtime'].items()):
        current = fresh['runtime'].get(path)
        if current is None and not inside(ROOT, path).is_file():
            drift.append(f'{path} was deleted since the freeze')
        elif current is None:
            drift.append(f'{path} is no longer part of the runtime import closure')
        elif current != frozen_hash:
            drift.append(f'{path} changed')
    for path in sorted(set(fresh['runtime']) - set(recorded['runtime'])):
        drift.append(f'{path} is now imported by the coordinator and was not frozen')
    if drift:
        raise Blocked('the N9 runtime source changed since the freeze: ' + '; '.join(drift)
                      + '. A rollout cannot be started on code that is not the code that was frozen; '
                        're-freeze, or revert the files named.')
    return {'runtime_files': len(fresh['runtime']), 'runtime_drift': [],
            'report_only_changed': [path for path, frozen in sorted(recorded.get('report_only', {}).items())
                                    if fresh['report_only'].get(path) not in (None, frozen)],
            'manifest': fresh}



# --------------------------------------------------------------------------- freeze


def verify_recovery_acceptance(c: dict, operational=None) -> dict:
    """Reproduce the strict real recovery receipt instead of accepting a PASS string."""
    from n9_recovery_check import verify_complete
    declared = c.get('acceptance_evidence', {}).get('recovery') or {}
    try:
        paths = {name: inside(ROOT, declared[name]) for name in ('receipt', 'config', 'run', 'snapshot')}
        if not paths['receipt'].is_file():
            raise Blocked(f'intra-cell recovery pending: {paths["receipt"]} is absent')
        receipt = read_json(paths['receipt'])
        if receipt.get('schema') != 'n9-intracell-recovery-acceptance-v1' or receipt.get('verdict') != 'PASS':
            raise Blocked('intra-cell recovery receipt is not an accepted strict check')
        dev = read_json(paths['config'])
        if matrix_digest(dev, matrix(dev)) != matrix_digest(c, matrix(c)):
            raise Blocked('recovery configuration does not describe this formal scientific matrix')
        actual = (verify_complete(paths['run'], paths['config'], paths['snapshot'],
                                  historical_runtime=operational['historical_recovery_runtime'])
                  if operational else verify_complete(paths['run'], paths['config'], paths['snapshot']))
        if {k: v for k, v in receipt.items() if k != 'verified'} != \
                {k: v for k, v in actual.items() if k != 'verified'}:
            raise Blocked('intra-cell recovery acceptance no longer reproduces from raw evidence')
        return {'verdict': 'PASS', 'schema': receipt['schema'], 'episodes': actual['episodes'],
                'paused_committed': actual['paused_committed'], 'paused_expected': actual['paused_expected'],
                'files': {str(paths[name].relative_to(ROOT)): file_hash(paths[name])
                          for name in ('receipt', 'config', 'snapshot')}}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Blocked(f'intra-cell recovery evidence refused: {exc}') from exc


def check_recovery_acceptance(recorded: dict, c: dict, operational=None) -> dict:
    if not isinstance(recorded, dict) or recorded.get('verdict') != 'PASS' or not recorded.get('files'):
        raise Blocked('the freeze lacks verified intra-cell recovery evidence; re-freeze after acceptance')
    for path, expected in recorded['files'].items():
        if file_hash(inside(ROOT, path)) != expected:
            raise Blocked(f'recovery receipt changed since the freeze: {path}')
    fresh = verify_recovery_acceptance(c, operational) if operational else verify_recovery_acceptance(c)
    if fresh != recorded:
        raise Blocked('recovery evidence differs from the frozen receipt')
    return fresh


def freeze(c: dict, run, config_path, root=None) -> dict:
    """Write the immutable protocol record. Refuse while any gate is unmet.

    The config *declares* the gates and names the receipts that settle them; the freeze record stores
    what those receipts said when they were read, re-derived rather than copied. That split matters in
    both directions: a config edited to claim a gate passed changes the config hash the freeze
    protects, and a receipt edited after the freeze no longer hashes to what the freeze recorded.
    Neither route ends in a launch.
    """
    run = formal_run(run, root)
    if c.get('development_only'):
        raise Blocked(f'{c["identity"]} is a development configuration and cannot be frozen; it exists '
                      'to pause and resume a bounded number of episodes. Freeze '
                      'configs/n9_spatial_response.json, which is what the rehearsal receipts '
                      'evidence')
    cells = matrix(c)
    audit = audit_seeds(c)
    if audit['verdict'] != 'FREE_AS_FAR_AS_THE_SOURCES_SHOW':
        raise Blocked(f'the seed audit did not come back free: {audit["claims"]}')
    geometry = audit_geometry(c)
    if geometry['verdict'] != 'PASS':
        raise Blocked(f'the geometry audit failed: {geometry["failures"]}')
    disk = disk_estimate(c, len(cells), c['evaluation']['num_episodes'])
    if not disk['fits']:
        raise Blocked(f'the predicted storage ({disk["gib_needed"]} GiB) does not fit the free '
                      f'{disk["free_gib"]} GiB')
    if c['budget']['estimated_active_hours'] > c['budget']['total_active_hours_cap']:
        raise Blocked(f'the estimate ({c["budget"]["estimated_active_hours"]} h) already exceeds the '
                      f'cap; return a revised matrix instead of raising the cap')
    checkpoints = checkpoint_audit(c)
    # Everything above this line is a check the runner performs. Everything below it is a check the
    # runner refuses to perform by reading the config instead: the two acceptances are re-derived from
    # the receipts on disk, and the runtime sources are hashed, before anything is written.
    evidence = acceptance_evidence(c, checkpoints)
    support = audit_support(c)
    recovery = verify_recovery_acceptance(c)
    manifest = n9_source_manifest()
    gates = {'n8_closure_accepted': f"VERIFIED AGAINST {evidence['n8_closure']['gate']}",
             'checkpoint_identity_audit': 'PASS',
             'demonstration_support_audit': 'PASS',
             'seed_audit': audit['verdict'], 'geometry_audit': geometry['verdict'],
             'freeze': 'WRITTEN',
             'rehearsal': f"VERIFIED AGAINST {evidence['rehearsal']['cells_accepted']} of "
                          f"{evidence['rehearsal']['cells_expected']} cell receipts in "
                          f"{evidence['rehearsal']['receipt_dir']}",
             'runtime_source': f"{len(manifest['runtime'])} files in the coordinator import closure",
             'intra_cell_recovery': 'VERIFIED AGAINST paused 10/20 and completed development evidence',
             'report_source': f"{len(manifest['report_only'])} report-only files, separated",
             'launch_authorized': c['gates']['launch_authorized']}
    payload = {'schema': 'n9-frozen-protocol-v1', 'frozen_at': now(), 'protocol': PROTOCOL,
               'verdict': 'PASS',
               'config_path': str(Path(config_path).relative_to(ROOT)),
               'config_hash': file_hash(inside(ROOT, config_path)),
               'config': c, 'matrix_digest': matrix_digest(c, cells), 'cells': cells,
               'checkpoints': checkpoints, 'seed_audit': audit, 'geometry_audit': geometry,
            'demonstration_support': support,
            'recovery_acceptance': recovery,
               'acceptance_evidence': evidence, 'source_manifest': manifest,
               'code_fingerprint': code_fingerprint(), 'disk': disk,
               'gates': gates,
               'budget': c['budget'],
               'launch_authorized': False,
               'authorization_note': 'frozen before any N9 outcome existed. This record does not '
                                     'authorise a launch; --launch additionally requires the '
                                     '--confirm-frozen flag, which only an operator may pass.'}
    if run.exists() and any(run.iterdir()):
        raise Blocked(f'{run} is not empty; a freeze is written once per run path')
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / 'frozen_protocol.json', payload)
    write_json(run / 'SEED_AUDIT.json', audit)
    write_json(run / 'GEOMETRY_AUDIT.json', geometry)
    write_json(run / 'TRAINING_SUPPORT_AUDIT.json', payload['demonstration_support'])
    write_json(run / 'manifest.json', {'protocol': PROTOCOL, 'identity': c['identity'],
                                       'config': c, 'code': payload['code_fingerprint'],
                                       'matrix_digest': payload['matrix_digest'],
                                       'cells': cells, 'frozen_hash': payload['config_hash'],
                                       # The one monitor the project has walks a plan of node
                                       # directories; N9's cells are that plan, so the operator sees
                                       # 78 rows instead of an empty table.
                                       'plan': [{'id': cell['id'], 'kind': 'eval',
                                                 'model_id': cell['model_id'],
                                                 'condition_id': cell['condition_id'],
                                                 'arm': c['data_arm'],
                                                 'seed': n9_seed(c, cell['model_id'])}
                                                for cell in cells]})
    return payload


def require_frozen(run: Path, c: dict) -> dict:
    """Everything a launch depends on, re-checked against the freeze rather than trusted to it."""
    path = run / 'frozen_protocol.json'
    if not path.is_file():
        raise Blocked(f'{path} is absent: N9 refuses to run an unfrozen matrix')
    record = read_json(path)
    if record.get('schema') != 'n9-frozen-protocol-v1':
        raise Blocked(f'{path} is not an N9 freeze record')
    if record.get('config_hash') != file_hash(inside(ROOT, record['config_path'])):
        raise Blocked('the config on disk no longer matches the frozen one')
    if record.get('config') != c:
        raise Blocked('the config passed to this run is not the config that was frozen')
    if record.get('matrix_digest') != matrix_digest(c, matrix(c)):
        raise Blocked('the matrix no longer matches the frozen digest')
    if record.get('code_fingerprint') != code_fingerprint():
        raise Blocked('the frozen code fingerprint no longer matches src/ and scripts/*.ps1')
    # The two checks below are the cheap ones that used to be missing entirely: the coordinator's own
    # source was outside every fingerprint, and the acceptance gate was a string copied from the
    # config. They read only small receipt files and the identities this record already stores, so
    # they run ahead of the six-checkpoint re-verification rather than after it.
    approved = resume_support.amendment(run, record)
    source_record = dict(record.get('source_manifest') or {})
    if approved:
        source_record['runtime'] = approved['approved_runtime']
    check_source_manifest(source_record)
    check_acceptance_evidence(record.get('acceptance_evidence'), c, record.get('checkpoints') or {})
    check_support_evidence(record.get('demonstration_support'))
    check_recovery_acceptance(record.get('recovery_acceptance'), c, approved)
    for name, digest_value in sorted(record['checkpoints'].items()):
        current = processor_hashes(inside(ROOT, digest_value['checkpoint']))
        if current != digest_value['processors']:
            raise Blocked(f'{name}: the checkpoint or its processors changed since the freeze')
    for key, want in (('seed_audit', 'FREE_AS_FAR_AS_THE_SOURCES_SHOW'), ('geometry_audit', 'PASS')):
        verdict = str((record.get(key) or {}).get('verdict'))
        if verdict != want:
            raise Blocked(f'the frozen {key} verdict is {verdict!r}, not {want!r}')
    if not record.get('disk', {}).get('fits'):
        raise Blocked('the frozen disk prediction does not fit; revisit the matrix, not the estimate')
    return record


# --------------------------------------------------------------------------- one cell


def resolve_control_root(control_root, rehearsal: bool) -> Path:
    """Where the STOP marker for this run lives. A formal matrix always answers to the project root.

    The redirect exists so a test can drive the pause path without creating or deleting the project-wide
    marker, which is a real control on a real campaign: clearing a pause an operator asked for is not
    something a unit test gets to do by accident. Accepting it for a formal run would let a launch step
    over that marker, so the option is refused there rather than merely discouraged.
    """
    if control_root is None:
        return ROOT
    path = inside(ROOT, control_root)
    if not rehearsal:
        raise Blocked('only a development run may keep its STOP marker away from the project root: a '
                      f'formal matrix is paused by {ROOT / "STOP"} and by nothing else')
    return path


def evaluate_cell(run: Path, cell: dict, c: dict, progress=None, control_root=None) -> dict:
    """Run one cell: 100 resets in ten frozen batches, through the rollout code already in service."""
    stop = Path(control_root) / 'STOP' if control_root else ROOT / 'STOP'
    probe = c.get('recovery_probe')
    if probe and (not c.get('development_only') or not control_root
                  or Path(control_root).resolve() == ROOT.resolve()
                  or not inside(ROOT, run).is_relative_to(ROOT / '.runtime')):
        raise Blocked('scheduled recovery STOP requires a development run and isolated control root')
    node_dir = run / cell['id']
    model = model_of(c, cell['model_id'])
    condition = condition_of(c, cell['condition_id'])
    checkpoint = inside(ROOT, model['checkpoint'])
    identity = {'processors': processor_hashes(checkpoint), 'seed_base': c['evaluation']['seed_base'],
                'count': c['evaluation']['count_per_cell'], 'code': code_fingerprint()}
    frozen = cell_identity(c, cell, model, condition, identity)
    evaluator = frozen['evaluator']
    jobs = cell_jobs(frozen, model['mode'])
    plan = batch_plan(jobs, model['batch'])
    if node_dir.exists() and (node_dir / 'manifest.json').is_file():
        if read_json(node_dir / 'manifest.json') != frozen:
            raise ValueError(f'{cell["id"]}: cell identity drift since it was first written')
    else:
        node_dir.mkdir(parents=True, exist_ok=True)
        write_json(node_dir / 'manifest.json', frozen)
    if (node_dir / 'gate.json').is_file() and verify_records(node_dir, jobs)['verdict'] == 'PASS':
        return read_json(node_dir / 'gate.json')
    for name, value in (('jobs.json', jobs), ('batches.json', plan)):
        path = node_dir / name
        if path.is_file():
            if read_json(path) != value:
                raise ValueError(f'{cell["id"]}: {name} no longer matches the frozen plan; a cell is '
                                 'never re-planned after evidence exists')
        else:
            write_json(path, value)
    by_key = {job['key']: job for job in jobs}
    prior = read_json(node_dir / 'elapsed.json')['seconds'] if (node_dir / 'elapsed.json').is_file() else 0.
    cap_hours = c['budget']['cell_active_hours_cap']
    if prior >= cap_hours * 3600:
        raise batched.Paused(f'{cell["id"]}: cell budget of {cap_hours} active hours is spent')
    started = time.monotonic()
    backend = None
    written = 0
    live={'batch':0,'start':time.monotonic()}

    def tick(step,limit,running,batch_size):
        write_json(node_dir/'progress.json',
                   {'status':'RUNNING','updated':now(),'batch_number':live['batch'],
                    'batches':len(plan),'episodes_committed':sum(
                        (node_dir/'episodes'/(job['key']+'.json')).is_file() for job in jobs),
                    'episodes_expected':len(jobs),'tick':step,'tick_limit':limit,
                    'episodes_running':running,'batch_size':batch_size,
                    'batch_elapsed_s':round(time.monotonic()-live['start'],2)},overwrite=True)

    def make_backend():
        if model['policy'] == 'act':
            from spatial.backend import RealBackend
            adapter = RealBackend(device='cuda')
            adapter.paths[model['policy']] = checkpoint
            return adapter
        return batched.BatchRollout(model['checkpoint'])

    try:
        # A pause is honoured before anything is loaded and before every batch, not merely between
        # model calls: loading a policy to discover the campaign is paused wastes the minutes the
        # operator is trying to stop spending, and a group whose work is already committed needs no
        # policy at all.
        if resume_support.stop_requested(stop.parent):
            raise batched.Paused('STOP marker requested')
        for group in plan:
            if resume_support.stop_requested(stop.parent):
                raise batched.Paused('STOP marker requested')
            if prior + (time.monotonic() - started) >= cap_hours * 3600 - 60:
                raise batched.Paused(f'{cell["id"]}: cell budget nearly spent')
            slots = [by_key[entry['key']] for entry in group['slots']]
            live.update(batch=group['batch'],start=time.monotonic())
            pending = [job for job in slots
                       if not (node_dir / 'episodes' / (job['key'] + '.json')).exists()]
            if pending:
                if backend is None:
                    backend = make_backend()
                tick(0,c['evaluation']['max_steps'],len(slots),len(slots))
                if model['policy'] == 'act':
                    backend.progress_callback=lambda **value: tick(value['episode_steps'],value['episode_limit'],1,1)
                    for job in slots:
                        row, arrays = backend.episode(job, c['evaluation']['max_steps'])
                        batched.write_record(node_dir, job, row, arrays)
                        written += 1
                else:
                    for job, row, arrays in backend.rollout(slots, c['evaluation']['max_steps'],progress=tick):
                        batched.write_record(node_dir, job, row, arrays)
                        written += 1
            write_json(node_dir / 'progress.json',
                       {'status': 'RUNNING', 'updated': now(), 'batch_number': group['batch'],
                        'batches': len(plan), 'episodes_committed': sum(
                            1 for entry in by_key.values()
                            if (node_dir / 'episodes' / (entry['key'] + '.json')).exists()),
                        'episodes_expected': len(jobs), 'tick': None,
                        'tick_limit': c['evaluation']['max_steps'],
                        'batch_size': len(group['slots'])}, overwrite=True)
            write_json(node_dir / 'heartbeat.json',
                       {'status': 'RUNNING', 'cell': cell['id'], 'batch': group['batch'],
                        'batches': len(plan), 'episodes_written': written,
                        'episodes_expected': len(jobs),
                        'seconds': round(prior + time.monotonic() - started, 1),
                        'batch_size': len(slots), 'updated': now()}, overwrite=True)
            if progress:
                progress(cell['id'], group['batch'], len(plan))
            if (pending and probe and probe['cell'] == cell['id']
                    and probe['after_batch'] == group['batch']):
                request_path = run / 'recovery_pause_request.json'
                request = {'schema': 'n9-scheduled-recovery-stop-v1', 'requested': now(),
                           'run': str(run.resolve()), 'cell': cell['id'],
                           'after_batch': group['batch'], 'batches': len(plan),
                           'committed': sum(1 for job in jobs if
                                            (node_dir / 'episodes' / (job['key'] + '.json')).is_file()),
                           'expected': len(jobs), 'control_root': str(Path(control_root).resolve()),
                           'config_digest': digest(c), 'cell_identity_digest': digest(frozen),
                           'runtime_sources': n9_source_manifest()['runtime']}
                write_json(request_path, request)
                write_json(stop, {'requested': request['requested'], 'stage': 'n9',
                                  'reason': 'registered development recovery probe',
                                  'request': str(request_path)}, overwrite=True)
    finally:
        if backend is not None:
            backend.close()
        write_json(node_dir / 'elapsed.json', {'seconds': prior + time.monotonic() - started,
                                               'checkpoint_hash': identity['processors']['model.safetensors']},
                   overwrite=True)
    audit = verify_records(node_dir, jobs)
    rows = [read_json(node_dir / 'episodes' / (job['key'] + '.json')) for job in jobs]
    gate = dict(audit)
    gate.update({'checkpoint': model['checkpoint'], 'jobs_hash': digest(jobs), 'evaluator': evaluator,
                 'batch_size': model['batch'], 'max_steps': c['evaluation']['max_steps'],
                 'condition': condition, 'excluded_reset_seeds':
                 sorted(row['seed'] for row in rows if not row.get('valid')),
                 'cell': cell['id'], 'model_id': cell['model_id'], 'protocol': PROTOCOL})
    if audit['verdict'] != 'PASS':
        write_json(node_dir / 'gate.json', gate)
        raise ValueError(f'{cell["id"]}: record gate failed: {audit["errors"]} {audit["unexpected"]}')
    write_json(node_dir / 'gate.json', gate)
    write_json(node_dir / 'heartbeat.json', {'status': 'COMPLETE', 'cell': cell['id'],
                                             'completed': len(jobs), 'expected': len(jobs)},
               overwrite=True)
    return gate


# --------------------------------------------------------------------------- coordinator


def rehearsal_view(c: dict) -> dict:
    """The 2 x 2 = 4-cell development matrix on the development window, or nothing.

    A rehearsal is a view over the same code, not a second runner: it keeps the identity, batch-table
    and record rules of a formal cell, and differs only in which models, conditions and reset seeds it
    may touch, and in living outside runs/. The 40-episode total is the design's, not a knob.
    """
    wanted = c['rehearsal']
    if sorted(wanted['models']) != ['act_d24_3101', 'diffusion_d24_4301'] or \
            sorted(wanted['conditions']) != ['home', 'joint_x_p020']:
        raise Blocked('the rehearsal set is fixed by the design and may not be widened')
    cells = len(wanted['models']) * len(wanted['conditions'])
    return dict(c, models=[m for m in c['models'] if m['id'] in wanted['models']],
                conditions=[r for r in c['conditions'] if r['id'] in wanted['conditions']],
                evaluation=dict(c['evaluation'], seed_base=wanted['seed_base'],
                                count_per_cell=wanted['count_per_cell'],
                                num_cells=cells, num_episodes=wanted['episodes']),
                budget=dict(c['budget'],
                            total_active_hours_cap=wanted['hours_cap'],
                            cell_active_hours_cap=max(0.5, wanted['hours_cap'] / cells)))


def stage_command(cell: dict, run, config_path, rehearsal: bool = False, control_root=None) -> list:
    """One cell's child command, built in one place so the flags it needs cannot be forgotten.

    A rehearsal child has to be told it is in a rehearsal: its run directory lives under `.runtime`,
    not under `runs/`, so a child that only received `--run` would be refused by the formal-path guard
    before it evaluated anything. The authorisation is not re-asked here - the operator granted it to
    the coordinator, and this is the same authorised act continued in a child process. The control root
    travels for the same reason: a child that watched a different marker than its parent would keep
    rolling after the operator had asked the campaign to stop.
    """
    argv = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--stage',
            '--cell', cell['id'], '--run', str(run), '--config', str(config_path)]
    if rehearsal:
        argv += ['--rehearsal', '--authorize-rehearsal']
    if control_root is not None and Path(control_root).resolve() != ROOT:
        argv += ['--control-root', str(control_root)]
    return argv


def completed_gate(run, cell, config=None):
    """Validate completed evidence once, then use unchanged filesystem stamps on resume."""
    folder = run / cell['id']
    if not (folder / 'gate.json').is_file():
        return None
    if config is not None:
        model = model_of(config, cell['model_id'])
        identity = cell_identity(config, cell, model, condition_of(config, cell['condition_id']),
                                 {'processors': processor_hashes(inside(ROOT, model['checkpoint'])),
                                  'seed_base': config['evaluation']['seed_base'],
                                  'count': config['evaluation']['count_per_cell'], 'code': code_fingerprint()})
        if read_json(folder / 'manifest.json') != identity or read_json(folder / 'jobs.json') != cell_jobs(identity, model['mode']):
            raise Blocked(f'{cell["id"]}: completed cell no longer matches the scientific contract')
    def check():
        gate = read_json(folder / 'gate.json')
        if gate.get('verdict') != 'PASS':
            raise Blocked(f'{cell["id"]}: existing gate is not PASS')
        jobs = read_json(folder / 'jobs.json')
        audit = verify_records(folder, jobs)
        if audit['verdict'] != 'PASS' or gate.get('jobs_hash') != digest(jobs):
            raise Blocked(f'{cell["id"]}: completed evidence failed verification')
        if gate.get('cell') != cell['id'] or gate.get('observed') != len(jobs):
            raise Blocked(f'{cell["id"]}: completed gate identity/count mismatch')
        return gate
    files = [folder / name for name in ('gate.json', 'jobs.json', 'manifest.json', 'batches.json')]
    files += list((folder / 'episodes').glob('*.json')) + list((folder / 'traces').glob('*'))
    return resume_support.verified('completed-cell-v1', files, check)


def execute(run, config_path, confirm: bool, rehearsal: bool = False,
            rehearsal_authorized: bool = False, root=None, control_root=None) -> int:
    """The one coordinator for N9: frozen order, one child per cell, accumulated budget."""
    c = validate(read_json(config_path))
    root = Path(root) if root is not None else ROOT
    run = formal_run(run, root)
    if rehearsal:
        if not rehearsal_authorized:
            raise Blocked('the development rehearsal is a separate permission: pass '
                          '--authorize-rehearsal, and only after the rehearsal/rehearsal-code gate is '
                          'satisfied')
        c, run = rehearsal_view(c), inside(ROOT, c['rehearsal']['root'])
    elif not confirm:
        raise Blocked('--launch needs --confirm-frozen for the formal matrix, or '
                      '--authorize-rehearsal for the development window: a launch is never implied by '
                      'the presence of a frozen run directory')
    control = resolve_control_root(control_root, rehearsal)
    cells = matrix(c)
    manifest = run / 'manifest.json'
    if rehearsal:
        # The rehearsal is not a frozen matrix and must never look like one: it gets its own record
        # saying which view produced it, and it lives outside runs/.
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / 'rehearsal_record.json',
                   {'generated': now(), 'view': 'rehearsal', 'cells': [cell['id'] for cell in cells],
                    'seed_window': [c['rehearsal']['seed_base'],
                                    c['rehearsal']['seed_base'] + c['rehearsal']['count_per_cell'] - 1],
                    'hours_cap': c['rehearsal']['hours_cap'],
                    'excluded_from_formal_results': True,
                    'acceptance': 'integrity, finite actions and correct recovery. A low success rate '
                                  'is a result, not a technical failure, and nothing here is tuned '
                                  'against it.'}, overwrite=True)
    elif not manifest.is_file():
        raise Blocked(f'{run} has no manifest.json: it is not a frozen N9 run')
    state = recover_dead_children(run,read_state(run))
    if state.get('children'):
        raise Blocked(f'{run} still records live children: {state["children"]}')
    total_cap = resume_support.cap_hours(run, c) * 3600
    if budget_used(state) >= total_cap:
        write_status(run, state, 'TOTAL_BUDGET', cells, {})
        print('total active-hours cap already spent; nothing started', flush=True)
        return EXIT_PAUSED
    # The expensive re-verification - six checkpoints and their processors - comes after every cheap
    # refusal, so "something is already writing this run" and "the cap is spent" are answered in
    # milliseconds rather than after a 30 GB read.
    if not rehearsal:
        write_status(run, state, 'VERIFYING', cells, {})
        print('VERIFYING frozen evidence (unchanged checkpoints use the local verification cache)', flush=True)
        require_frozen(run, c)
    # The child's stdout goes to run/logs/, and the coordinator opens those files in exclusive mode:
    # a rehearsal run directory is created by this function, so its log directory has to be too,
    # rather than being a side effect of the detached launcher as it is for every other stage.
    (run / 'logs').mkdir(parents=True, exist_ok=True)
    with ProjectLock(run):
        if resume_support.stop_requested(control):
            (control / 'STOP').unlink()
        state['active_since'] = time.time()
        state['coordinator']=process_identity(os.getpid())
        write_state(run, state)
        complete = {cell_id: value for cell_id, value in summary_of(run, c)['verdicts'].items() if value == 'PASS'}
        try:
            for cell in cells:
                if resume_support.stop_requested(control):
                    write_status(run, state, 'STOP', cells, complete)
                    print('STOP marker present; pausing at the cell boundary', flush=True)
                    return EXIT_PAUSED
                spent = budget_used(state)
                if spent >= total_cap:
                    write_status(run, state, 'TOTAL_BUDGET', cells, complete)
                    print('campaign cap reached; stopping safely at the cell boundary', flush=True)
                    return EXIT_PAUSED
                existing = completed_gate(run, cell, c)
                if existing:
                    complete[cell['id']] = 'PASS'
                    write_status(run, state, 'SKIPPING_VERIFIED', cells, complete, cell['id'])
                    continue
                child = subprocess.Popen(
                    stage_command(cell, run, config_path, rehearsal, control),
                    stdout=open(run / 'logs' / f'{cell["id"]}_{int(time.time())}.log', 'xb'),
                    stderr=subprocess.STDOUT, cwd=ROOT, shell=False)
                state['children'] = [dict(process_identity(child.pid),cell=cell['id'])]
                write_state(run, state)
                write_status(run, state, 'RUNNING', cells, complete, cell['id'])
                code = child.wait()
                state['children'] = []
                reconcile(state, c)
                write_state(run, state)
                if code in (EXIT_PAUSED,):
                    write_status(run, state, 'PAUSED', cells, complete)
                    reason = safe_json(run / cell['id'] / 'pause_reason.json').get('reason', 'child pause; see cell log')
                    print(f'{cell["id"]} paused: {reason}', flush=True)
                    return EXIT_PAUSED
                if code != EXIT_DONE:
                    write_status(run, state, 'FAILED', cells, complete)
                    print(f'{cell["id"]} exited {code}; see logs', flush=True)
                    return EXIT_FAILED
                gate = run / cell['id'] / 'gate.json'
                complete[cell['id']] = read_json(gate)['verdict'] if gate.is_file() else 'NO_GATE'
            write_status(run, state, 'COMPLETE', cells, complete)
            return EXIT_DONE
        finally:
            reconcile(state, c)
            state['active_since'] = None
            write_state(run, state)


def reconcile(state: dict, c: dict) -> None:
    """Fold the span since the last fold into used_seconds, then re-base the clock.

    Without the re-base, a coordinator that folds once per cell measures cell 1 as T, cell 2 as the
    whole run so far, cell 3 as the whole run so far again, and reports a run of four cells as if it
    had taken 3.3 times its wall clock. The N9 rehearsal caught this: 953.9 s of wall clock and
    936.1 s of summed per-cell elapsed against 3102.8 s accumulated here. The meter, not the machine,
    was wrong - and a meter that over-reads is as dangerous as one that under-reads, because the next
    operator will raise the cap to clear it.
    """
    if state.get('active_since'):
        moment = time.time()
        state['used_seconds'] = round(float(state.get('used_seconds') or 0.) +
                                      moment - state['active_since'], 3)
        state['active_since'] = moment


def summary_of(run: Path, c: dict) -> dict:
    cells = matrix(c)
    done, attempted, valid, excluded, errors, gates = [], 0, 0, 0, 0, {}
    for cell in cells:
        gate_path = run / cell['id'] / 'gate.json'
        if not gate_path.is_file():
            continue
        gate = read_json(gate_path)
        gates[cell['id']] = gate.get('verdict')
        if gate.get('verdict') != 'PASS':
            errors += 1
        attempted += int(gate.get('observed') or 0)
        valid += int(gate.get('valid') or 0)
        excluded += len(gate.get('excluded_reset_seeds') or [])
        if gate.get('verdict') == 'PASS':
            done.append(cell['id'])
    return {'protocol': PROTOCOL, 'identity': c['identity'], 'cells_total': len(cells),
            'cells_pass': len(done), 'cells_failed_or_missing': len(cells) - len(done),
            'episodes_attempted': attempted, 'episodes_expected': c['evaluation']['num_episodes'],
            'episodes_valid': valid, 'episodes_excluded_initial_success': excluded,
            'gate_errors': errors, 'verdicts': gates}


def write_status(run: Path, state: dict, status: str, cells: list, complete: dict,
                 current: str = '') -> None:
    write_json(run / 'heartbeat.json',
               {'status': status, 'cell': current, 'updated': now(),
                'cells_complete': len(complete), 'cells_expected': len(cells),
                'used_seconds': round(budget_used(state), 1)}, overwrite=True)


def status(run, config_path, root=None) -> dict:
    c = validate(read_json(config_path))
    run = formal_run(run, root)
    payload = summary_of(run, c)
    payload['state'] = read_state(run)
    payload['run'] = str(run)
    payload['budget_used_seconds'] = round(budget_used(payload['state']), 1)
    payload['budget_hours_cap'] = resume_support.cap_hours(run, c)
    payload['stop_marker'] = resume_support.stop_requested(root or ROOT)
    return payload


def start_detached(run, config_path) -> int:
    """Validate, then hand the coordinator to a detached process so a closed window cannot kill it."""
    c = validate(read_json(config_path))
    target = formal_run(run)
    if not (target / 'frozen_protocol.json').is_file():
        raise Blocked(f'{target} is not frozen; run --freeze first')
    # Verified here as well as in the child, so a drifted receipt or a changed coordinator is a
    # refusal the operator reads on their own terminal rather than a line in a log nobody opened.
    require_frozen(target, c)
    logs = target / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    logpath = logs / f'coordinator_{int(time.time())}.log'
    before = time.time()
    flags = 0x00000008 | 0x00000200 if os.name == 'nt' else 0
    subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--launch',
                      '--confirm-frozen', '--run', str(target), '--config', str(config_path)],
                     stdout=open(logpath, 'xb'), stderr=subprocess.STDOUT, cwd=ROOT,
                     creationflags=flags, shell=False)
    deadline = time.time() + 120
    while time.time() < deadline:
        heartbeat = batched.fresh_heartbeat(target / 'heartbeat.json', before)
        if heartbeat is not None:
            alive, shown = batched.heartbeat_alive(heartbeat)
            print(f'{"RUNNING" if alive else "NOT RUNNING"} status={shown}; log {logpath}', flush=True)
            return EXIT_DONE if alive else EXIT_FAILED
        time.sleep(1.0)
    print(f'no fresh heartbeat within 120 s; coordinator log tail: '
          f'{batched.coordinator_tail(logpath)}', flush=True)
    return EXIT_FAILED


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='N9 spatial response coordinator')
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--run', default=None,
                        help=f'defaults to {DEFAULT_RUN.relative_to(ROOT)}; --preflight prints '
                             'the matrix-named path this design asks to be frozen under')
    parser.add_argument('--preflight', action='store_true', help='read-only validation and estimates')
    parser.add_argument('--audit-seeds', action='store_true')
    parser.add_argument('--audit-support', action='store_true')
    parser.add_argument('--audit-geometry', action='store_true', help='reset-level checks, no policy')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--confirm-frozen', action='store_true',
                        help='the operator\'s authorization that this frozen matrix may run')
    parser.add_argument('--start-detached', action='store_true')
    parser.add_argument('--pause', action='store_true')
    parser.add_argument('--stage', action='store_true', help='coordinator child: one cell only')
    parser.add_argument('--cell', default='')
    parser.add_argument('--rehearsal', action='store_true',
                        help='the separate development window and the two registered models only')
    parser.add_argument('--authorize-rehearsal', action='store_true',
                        help='the authorization for the 40-episode development rehearsal, which is a '
                             'distinct permission from --confirm-frozen')
    parser.add_argument('--control-root', default=None,
                        help='where the STOP marker for a development run lives; a formal matrix is '
                             'paused only by the project marker and refuses this option')
    args = parser.parse_args(argv)
    config_path = Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config
    args.run = args.run or DEFAULT_RUN
    if args.pause:
        marker = (Path(args.control_root) / 'STOP') if args.control_root else ROOT / 'STOP'
        marker = inside(ROOT, marker)
        write_json(marker, {'requested': now(), 'stage': 'n9',
                            'note': 'pause requested by operator'}, overwrite=True)
        print(f'STOP written at {marker}', flush=True)
        return EXIT_DONE
    c = read_json(config_path)
    if args.status:
        print(json.dumps(status(args.run, config_path), indent=1)[:6000], flush=True)
        return EXIT_DONE
    if args.audit_seeds:
        print(json.dumps(audit_seeds(validate(c)), indent=1), flush=True)
        return EXIT_DONE
    if args.audit_support:
        print(json.dumps(audit_support(validate(c)), indent=1), flush=True)
        return EXIT_DONE
    if args.audit_geometry:
        payload = audit_geometry(validate(c))
        print(json.dumps(payload, indent=1), flush=True)
        return EXIT_DONE if payload['verdict'] == 'PASS' else EXIT_FAILED
    if args.preflight:
        c = validate(c)
        cells = matrix(c)
        audit = audit_seeds(c)
        checkpoints = checkpoint_audit(c)
        # Reported, never assumed: the gate block only declares what should be true, so the two lines
        # an operator most needs are what the receipts actually say right now and what --freeze would
        # refuse. A refusal here is preflight doing its job, not a failure of it.
        try:
            evidence = acceptance_evidence(c, checkpoints)
            support = audit_support(c)
            recovery = verify_recovery_acceptance(c)
            acceptance = {'verdict': 'VERIFIED',
                          'n8_closure': {'package': evidence['n8_closure']['package'],
                                         'gate': evidence['n8_closure']['gate'],
                                         'nodes': evidence['n8_closure']['nodes'],
                                         'records': evidence['n8_closure']['records'],
                                         'checkpoints_covered':
                                             evidence['n8_closure']['checkpoints_covered_by_receipt']},
                          'rehearsal': {'cells': f"{evidence['rehearsal']['cells_accepted']}/"
                                                  f"{evidence['rehearsal']['cells_expected']}",
                                        'episodes': evidence['rehearsal']['episodes'],
                                        'receipt_dir': evidence['rehearsal']['receipt_dir']}}
            acceptance['training_support'] = {'verdict': support['verdict'],
                                               'models': len(support['models']),
                                               'demonstrations': len(support['initial_geometry'])}
            acceptance['intra_cell_recovery'] = recovery
        except (Blocked, ValueError) as exc:
            acceptance = {'verdict': 'REFUSED', 'reason': str(exc)}
        report = {'config': str(config_path), 'schema': c['schema'], 'identity': c['identity'],
                  'status': c['status'], 'cells': len(cells),
                  'episodes': c['evaluation']['num_episodes'], 'seed_audit': audit['verdict'],
                  'claimed_formal_seeds': audit['formal_seeds_claimed'],
                  'checkpoints': checkpoints, 'disk': disk_estimate(
                      c, len(cells), c['evaluation']['num_episodes']),
                  'code_fingerprint': code_fingerprint(),
                  'runtime_source_files': len(n9_source_manifest()['runtime']),
                  'acceptance_evidence': acceptance,
                  'budget_hours': c['budget']['total_active_hours_cap'],
                  'estimated_active_hours': c['budget']['estimated_active_hours'],
                  'gates_unmet': [key for key in PENDING_KEYS
                                  if any(str(c['gates'].get(key, '')).upper().startswith(prefix)
                                         for prefix in GATE_UNMET)],
                  'gates_are_declarations': True,
                  'suggested_run': suggested_run(c),
                  'formal_launch': False,
                  'note': 'preflight writes nothing and authorises nothing'}
        print(json.dumps(report, indent=1), flush=True)
        return EXIT_DONE
    if args.freeze:
        try:
            payload = freeze(validate(c), args.run, config_path)
        except Blocked as exc:
            print(f'REFUSED: {exc}', flush=True)
            return EXIT_FAILED
        print(json.dumps({'frozen': str(Path(args.run) / 'frozen_protocol.json'),
                          'matrix_digest': payload['matrix_digest'],
                          'config_hash': payload['config_hash'],
                          'seed_audit': payload['seed_audit']['verdict'],
                          'acceptance_evidence': payload['acceptance_evidence']['verdict'],
                          'n8_package': payload['acceptance_evidence']['n8_closure']['package'],
                          'rehearsal_cells': payload['acceptance_evidence']['rehearsal']['cells_accepted'],
                          'runtime_source_files': len(payload['source_manifest']['runtime']),
                          'disk_gib': payload['disk']['gib_needed'],
                          'launch_authorized': payload['launch_authorized']}, indent=1), flush=True)
        return EXIT_DONE
    if args.start_detached:
        try:
            return start_detached(args.run, config_path)
        except Blocked as exc:
            print(f'REFUSED: {exc}', flush=True)
            return EXIT_FAILED
    if args.stage:
        c = validate(read_json(config_path))
        if args.rehearsal:
            if not args.authorize_rehearsal:
                raise Blocked('a rehearsal cell needs --authorize-rehearsal as well as --stage')
            c, run = rehearsal_view(c), inside(ROOT, c['rehearsal']['root'])
        else:
            run = formal_run(args.run)
            require_frozen(run, c)
        control = resolve_control_root(args.control_root, args.rehearsal)
        cells = {cell['id']: cell for cell in matrix(c)}
        if args.cell not in cells:
            raise Blocked(f'{args.cell!r} is not one of the {len(cells)} registered cells')
        try:
            gate = evaluate_cell(run, cells[args.cell], c, control_root=control)
            print(f'COMPLETE {args.cell}: {gate["verdict"]} '
                  f'{gate.get("successes")}/{gate.get("valid")}', flush=True)
            return EXIT_DONE
        except batched.Paused as exc:
            write_json(run / args.cell / 'pause_reason.json',
                       {'reason': str(exc), 'updated': now(), 'stop': safe_json(control / 'STOP')}, overwrite=True)
            print(f'PAUSED {args.cell}: {exc}', flush=True)
            return EXIT_PAUSED
    if args.launch:
        try:
            return execute(args.run, config_path, args.confirm_frozen, args.rehearsal,
                           args.authorize_rehearsal, control_root=args.control_root)
        except (Blocked, ValueError) as exc:
            print(f'REFUSED: {exc}', flush=True)
            return EXIT_FAILED
    parser.print_help()
    return EXIT_FAILED


if __name__ == '__main__':
    sys.exit(main())
