"""New bounded diagnostic hosted by the existing operation lifecycle, never a training retry."""
import os
import shutil
from pathlib import Path
import threading
import time
import uuid

from .storage import ROOT, PROJECT, inside, read_json, write_json, file_hash, digest
from .runtime import Blocked, owner_alive, should_stop
from .telemetry import durable_elapsed, progress, read_progress

PLAN_PATH = ROOT / 'configs/cubeplace_horizon_20261009/PLAN.json'
PLACEMENT_PLAN_PATH = ROOT / 'configs/cubeplace_placement_20261010/PLAN.json'
ABLATION_PLAN_PATH = ROOT / 'configs/cubeplace_placement_ablation_20261010/PLAN.json'
PROVENANCE_PLAN_PATH = ROOT / 'configs/cubeplace_provenance_20261010/PLAN.json'
RESIDUAL_PLAN_PATH = ROOT / 'configs/cubeplace_residual_20261011/PLAN.json'


def plan_path_for(kind):
    if kind == 'cubeplace_horizon':
        return PLAN_PATH
    if kind == 'cubeplace_placement':
        return PLACEMENT_PLAN_PATH
    if kind == 'cubeplace_ablation':
        return ABLATION_PLAN_PATH
    if kind == 'cubeplace_provenance':
        return PROVENANCE_PLAN_PATH
    if kind == 'cubeplace_residual':
        return RESIDUAL_PLAN_PATH
    raise Blocked('Unknown diagnostic operation kind')


def results_module(plan):
    if plan.get('schema') == 'cubeplace-residual-plan-v1':
        from . import residual_results
        return residual_results
    if plan.get('schema') == 'cubeplace-provenance-plan-v1':
        from . import provenance_results
        return provenance_results
    if plan.get('schema') in ('cubeplace-placement-plan-v1', 'cubeplace-ablation-plan-v1'):
        from . import placement_results
        return placement_results
    from . import horizon_results
    return horizon_results


def _evidence_path(value):
    """Cycle evidence may live in the lab or in the project reports tree, but nowhere else."""
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    for allowed in (ROOT, PROJECT / 'reports'):
        if resolved == allowed or allowed in resolved.parents:
            return resolved
    raise Blocked('P03 evidence path escapes the lab and the project reports tree: ' + value)


def _load_ablation_plan(p):
    """P03 runs two single-factor conditions and reads the closed P02 arms as references."""
    from .placement_feedback import validate
    if p['operation_kind'] != 'cubeplace_ablation' or p['new_training_updates'] != 0 or p['automatic_additional_budget']:
        raise Blocked('P03 operation scope changed')
    if (p['episode_cap'], p['active_cap_seconds'], len(p['initial_states']), len(p['units']), len(p['reference_units'])) != (40, 1200, 10, 4, 6):
        raise Blocked('P03 frozen budget or coverage changed')
    if sum(u['episode_cap'] for u in p['units']) != 40 or sum(u['active_cap_seconds'] for u in p['units']) > p['active_cap_seconds']:
        raise Blocked('P03 unit budgets exceed the registered stage')
    if len(p['models']) != 2 or {m['arm'] for m in p['models']} != {'B'}:
        raise Blocked('P03 covers only the two B optimizer seeds')
    models = {f"{m['arm']}_{m['seed']}" for m in p['models']}
    new = {(u['model'], validate(u['feedback'])['mode']) for u in p['units']}
    if new != {(k, mode) for k in models for mode in ('xy_only', 'height_only')} or len(p['units']) != 4:
        raise Blocked('P03 requires both single factors on both B seeds')
    reference = {(u['model'], validate(u['feedback'])['mode']) for u in p['reference_units']}
    if reference != {(k, mode) for k in models for mode in ('baseline', 'hold', 'align')}:
        raise Blocked('P03 reference set must be the closed P02 baseline/hold/align arms')
    if any(u.get('execution_steps', 4) != 4 or u.get('read_only') is not True or u['source_operation'] != p['closed_P02_operation']
           for u in p['reference_units']):
        raise Blocked('P03 reference units must be marked read-only against the closed P02 operation')
    all_units = [*p['units'], *p['reference_units']]
    if len({u['run'] for u in all_units}) != len(all_units) or len({u['id'] for u in all_units}) != len(all_units):
        raise Blocked('P03 unit identities overlap')
    if any(u['id'] == r['id'] for u in p['units'] for r in p['reference_units']):
        raise Blocked('P03 new and reused unit ids collide')
    operation = inside(p['closed_P02_operation'])
    if file_hash(operation / 'results/RESULTS_MANIFEST.json') != p['closed_P02_results_manifest_sha256']:
        raise Blocked('P03 closed P02 evidence changed')
    if read_json(operation / 'state.json')['status'] != 'COMPLETE':
        raise Blocked('P03 requires P02 to stay complete')
    for key, path_key in (('reused_arm_equivalence', 'reused_arm_equivalence_sha256'), ('release_segmentation', 'release_segmentation_sha256')):
        evidence = _evidence_path(p[key])
        if file_hash(evidence) != p[path_key]:
            raise Blocked('P03 offline evidence changed: ' + key)
    equivalence = read_json(_evidence_path(p['reused_arm_equivalence']))
    if equivalence['status'] != 'PASS' or equivalence['source_controller_sha256'] != file_hash(ROOT / 'src/manipulation_lab/placement_feedback.py'):
        raise Blocked('P03 reused-arm equivalence no longer matches the current controller source')
    if equivalence['episodes_replayed'] != 120 or equivalence['p02_results_manifest_sha256'] != p['closed_P02_results_manifest_sha256']:
        raise Blocked('P03 reused-arm equivalence does not cover the closed P02 episodes')
    if read_json(operation / 'request.json')['plan']['initial_states'] != p['initial_states']:
        raise Blocked('P03 states differ from the states P02 actually ran')


def _load_provenance_plan(p):
    """P04 is one instrumented identity: two arms, capture on, nothing else changed."""
    from .placement_feedback import validate
    if p['operation_kind'] != 'cubeplace_provenance' or p['new_training_updates'] != 0 or p['automatic_additional_budget']:
        raise Blocked('P04 operation scope changed')
    if (p['episode_cap'], p['active_cap_seconds'], len(p['initial_states']), len(p['units'])) != (20, 720, 10, 2):
        raise Blocked('P04 frozen budget or coverage changed')
    if sum(u['episode_cap'] for u in p['units']) != 20 or sum(u['active_cap_seconds'] for u in p['units']) > p['active_cap_seconds']:
        raise Blocked('P04 unit budgets exceed the registered stage')
    if len(p['models']) != 1 or f"{p['models'][0]['arm']}_{p['models'][0]['seed']}" != 'B_886102':
        raise Blocked('P04 covers the single responsive B seed')
    cells = {(u['model'], validate(u['feedback'])['mode']) for u in p['units']}
    if cells != {('B_886102', 'baseline'), ('B_886102', 'xy_only')} or not all(u.get('attempt_provenance') is True for u in p['units']):
        raise Blocked('P04 requires both arms with attempt capture explicitly enabled')
    if any(u.get('execution_steps', 4) != 4 for u in p['units']):
        raise Blocked('P04 must keep the H4 four-step deployment')
    if len({u['run'] for u in p['units']}) != 2 or len({u['id'] for u in p['units']}) != 2:
        raise Blocked('P04 unit identities overlap')
    operation = inside(p['closed_P03_operation'])
    if file_hash(operation / 'results/RESULTS_MANIFEST.json') != p['closed_P03_results_manifest_sha256']:
        raise Blocked('P04 closed P03 evidence changed')
    if read_json(operation / 'state.json')['status'] != 'COMPLETE':
        raise Blocked('P04 requires P03 to stay complete')
    p03 = read_json(operation / 'results/RESULTS.json')
    if p03['attribution'] != 'XY_DOMINANT' or not p03['complete']:
        raise Blocked('P04 is only meaningful while the P03 single-factor verdict stands')
    for key, path_key in (('p0_forensic_readout', 'p0_forensic_readout_sha256'), ('p0_audit_xy', 'p0_audit_xy_sha256')):
        if file_hash(_evidence_path(p[key])) != p[path_key]:
            raise Blocked('P04 P0 forensic evidence changed: ' + key)
    audit = read_json(_evidence_path(p['p0_audit_xy']))
    if audit['episodes_verified'] != 10 or audit['raw_clip_step_timings_resolved'] != 0 or not audit['schema'].startswith('doastra-cubeplace-action-observability'):
        raise Blocked('P04 requires the completed P0 unknowability record')
    for u in p['units']:
        reference = p03['rates'][u['parity_reference']['p03_unit']]
        if (u['parity_reference']['p03_successes'] != reference['successes']
                or u['parity_reference']['p03_overridden_actions'] != reference['overridden_actions']
                or reference['eligible'] != len(p['initial_states'])):
            raise Blocked('P04 parity reference no longer matches the recorded P03 arm')


def load_plan(path=PLAN_PATH, *, verify_models=False):
    envelope = read_json(inside(path))
    p = envelope['payload']
    schemas = ('cubeplace-horizon-plan-v1', 'cubeplace-placement-plan-v1', 'cubeplace-ablation-plan-v1',
               'cubeplace-provenance-plan-v1', 'cubeplace-residual-plan-v1')
    if digest(p) != envelope['sha256'] or p['schema'] not in schemas:
        raise Blocked('H01 frozen plan checksum/schema changed')
    from .residual_contract import validate_plan as _load_residual_plan
    validators = {'cubeplace-ablation-plan-v1': _load_ablation_plan, 'cubeplace-provenance-plan-v1': _load_provenance_plan,
                  'cubeplace-residual-plan-v1': _load_residual_plan}
    if p['schema'] in validators:
        validators[p['schema']](p)
        if verify_models:
            for m in p['models']:
                cp = inside(m['checkpoint'])
                if file_hash(cp / 'state.pt') != m['checkpoint_sha256'] or file_hash(cp / 'checkpoint.json') != m['checkpoint_receipt_sha256']:
                    raise Blocked('Original fixed model checkpoint changed')
        return p
    placement = p['schema'] == 'cubeplace-placement-plan-v1'
    episodes, cap, states, units = (130, 3600, 10, 13) if placement else (180, 5400, 20, 9)
    if p['new_training_updates'] != 0 or p['episode_cap'] != episodes or p['active_cap_seconds'] != cap:
        raise Blocked('H01 does not permit training or expansion')
    if len(p['models']) != 4 or len(p['initial_states']) != states or len(p['units']) != units:
        raise Blocked('H01 requires four fixed models, two horizons and twenty paired states')
    if sum(u['episode_cap'] for u in p['units']) != episodes or sum(u['active_cap_seconds'] for u in p['units']) > cap:
        raise Blocked('H01 unit budgets exceed the registered stage')
    if placement:
        from .placement_feedback import validate
        if p['operation_kind'] != 'cubeplace_placement' or p['old_cp4'] != 'NOT_ENTERED':
            raise Blocked('P02 operation scope changed')
        expected = {(f"{m['arm']}_{m['seed']}", mode) for m in p['models'] for mode in ('baseline', 'hold', 'align')}
        cells = [(u['model'], validate(u['feedback'])['mode']) for u in p['units'] if u['kind'] == 'evaluation']
        if len(cells) != 12 or set(cells) != expected or any(u.get('execution_steps', 4) != 4 for u in p['units']):
            raise Blocked('P02 requires the complete three-condition four-model contrast')
        if len({u['run'] for u in p['units']}) != len(p['units']) or len({u['id'] for u in p['units']}) != len(p['units']):
            raise Blocked('P02 unit identities overlap')
        if file_hash(p['offline_audit']) != p['offline_audit_sha256'] or file_hash(inside(p['closed_H01_operation']) / 'results/RESULTS_MANIFEST.json') != p['closed_H01_results_manifest_sha256']:
            raise Blocked('P02 upstream completed evidence changed')
    if verify_models:
        for m in p['models']:
            cp = inside(m['checkpoint'])
            if file_hash(cp / 'state.pt') != m['checkpoint_sha256'] or file_hash(cp / 'checkpoint.json') != m['checkpoint_receipt_sha256']:
                raise Blocked('Original fixed model checkpoint changed')
    return p


def resource_policy(plan):
    from .learning import runtime_identity
    from .cubeplace_resources import policy_from_measurement
    b = plan['gpu_capacity']
    measurement = inside(b['measurement_path'])
    if file_hash(measurement) != b['measurement_sha256']:
        raise Blocked('Retained GPU measurement bytes changed')
    measured = read_json(measurement)
    if measured['runtime'] != runtime_identity():
        raise Blocked('ACT/runtime differs from the retained capacity measurement')
    for path, expected in b['unchanged_kernel_sha256'].items():
        if file_hash(ROOT / path) != expected:
            raise Blocked('Capacity-critical model/data/control kernel changed: ' + path)
    return policy_from_measurement(measured, measurement_path=b['measurement_path'], measurement_sha256=b['measurement_sha256'],
                                   desktop_reserve_mib=b['desktop_reserve_mib'], pressure_limit_percent=b['pressure_limit_percent'])


def resource_preflight(plan, *, inventory):
    from .cubeplace_resources import probe_capacity
    policy = resource_policy(plan)
    return {'basis': plan['gpu_capacity']['scope'], **probe_capacity(policy, inventory=inventory)}


def verify_request(operation):
    from .operator import fingerprint
    operation = inside(operation)
    r = read_json(operation / 'request.json')
    expected_plan = load_plan() if r.get('kind') == 'cubeplace_horizon' else load_plan(plan_path_for(r.get('kind')))
    current_source = fingerprint()
    source_ok = r['source'] == current_source
    if not source_ok and r.get('kind') == 'cubeplace_residual':
        accepted = r['source']
        revisions = sorted((operation / 'contract_runtime_revisions').glob('*.json'))
        for revision_path in revisions:
            revision = read_json(revision_path)
            if (revision.get('old_sources') != accepted or revision.get('plan_hash') != r['plan_hash']
                    or not revision.get('user_authorization') or revision.get('budget_changed')
                    or revision.get('scientific_inputs_changed')):
                raise Blocked('Invalid P2 append-only runtime revision')
            evidence = _evidence_path(revision['verification_file'])
            if (file_hash(evidence) != revision['verification_sha256']
                    or read_json(evidence).get('status') != 'PASS'):
                raise Blocked('P2 runtime revision verification changed or is not PASS')
            changes = {key for key in set(accepted) | set(revision['new_sources'])
                       if accepted.get(key) != revision['new_sources'].get(key)}
            if not changes.issubset(set(revision.get('allowed_paths', []))):
                raise Blocked('P2 runtime revision touches an unapproved source path')
            accepted = revision['new_sources']
        source_ok = accepted == current_source and bool(revisions)
    if not source_ok or r['plan'] != expected_plan:
        raise Blocked('H01 operation code/plan identity changed; old records remain unchanged')
    if r['plan_hash'] != digest(r['plan']):
        raise Blocked('H01 request checksum changed')
    return r


def disk_admission(plan, *, launching=False):
    minimum = plan['launch_disk_free_bytes'] if launching else plan['disk_floor_bytes']
    free = shutil.disk_usage(ROOT).free
    if free < minimum:
        raise Blocked(f'磁盘空间不足：可用{free / 1024**3:.2f} GiB，需要{minimum / 1024**3:.2f} GiB；请保留原证据并先释放空间')
    return free


def verify_preparation(path=None):
    from .operator import fingerprint
    p = load_plan(path) if path is not None else load_plan()
    ticket = read_json((inside(path) if path is not None else PLAN_PATH).parent / 'ACCEPTANCE.json')
    schemas = {'cubeplace-placement-plan-v1': 'cubeplace-placement-acceptance-v1',
               'cubeplace-ablation-plan-v1': 'cubeplace-ablation-acceptance-v1',
               'cubeplace-provenance-plan-v1': 'cubeplace-provenance-acceptance-v1',
               'cubeplace-residual-plan-v1': 'cubeplace-residual-acceptance-v1'}
    schema = schemas.get(p.get('schema'), 'cubeplace-horizon-acceptance-v1')
    if ticket.get('schema') != schema or ticket.get('status') != 'PASS' or ticket['source_sha256'] != digest(fingerprint()) or ticket['plan_sha256'] != digest(p):
        raise Blocked('H01 preparation evidence no longer matches current code/plan')
    if {i.get('scope') for i in ticket.get('evidence', [])} != {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}:
        raise Blocked('H01 preparation lacks affected execution/lifecycle evidence')
    for item in ticket['evidence']:
        if file_hash(inside(item['path'])) != item['sha256'] or item['exit_code'] != 0:
            raise Blocked('H01 engineering verification evidence changed')
    return ticket


def launch(plan_path=None):
    import psutil
    from .operator import ACTIVE, CONTROL, fingerprint, _spawn
    from .cubeplace_operation import worker_environment
    if plan_path is None:
        verify_preparation()
        plan = load_plan(verify_models=True)
    else:
        verify_preparation(plan_path)
        plan = load_plan(plan_path, verify_models=True)
    resource_policy(plan)
    disk_admission(plan, launching=True)
    if ACTIVE.exists() or (ROOT / '.runtime/worker.lock').exists():
        raise Blocked('另一任务持有运行锁；不会启动第二个worker')
    if (PROJECT / '.runtime/campaign.lock').exists() or (PROJECT / 'STOP').exists():
        raise Blocked('GPU独占任务/STOP仍有效，发车被拒绝；不会停止其他任务')
    if any((ROOT / u['run']).exists() for u in plan['units']):
        raise Blocked('已有H01输出，请使用明确operation恢复，不要重复发车')
    kind = plan.get('operation_kind', 'cubeplace_horizon')
    operation = CONTROL / 'operations' / (time.strftime('%Y%m%d_%H%M%S') + '_' + kind.removeprefix('cubeplace_') + '_' + uuid.uuid4().hex[:8])
    operation.mkdir(parents=True)
    write_json(operation / 'request.json', {'kind': kind, 'plan': plan, 'plan_hash': digest(plan),
                'source': fingerprint(), 'requested_at': time.time(), 'authorization': 'explicit user launch via H01 BAT/command'})
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'dispatch'}
    write_json(ACTIVE, token)
    try:
        result = _spawn(operation, python=ROOT / '.venv-train/Scripts/python.exe', env=worker_environment())
        write_json(ROOT / '.runtime/control' / plan.get('selection_file', 'horizon_selected.json'), {'operation': str(operation)}, replace=True)
        return result
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise


def verify_unit(unit):
    run = inside(unit['run'])
    if unit['kind'] == 'residual_training':
        report = read_json(run / 'TRAINING_REPORT.json')
        if not report.get('complete') or not (inside(report['head']) / 'head.json').is_file():
            raise Blocked('P2 residual head is not committed: ' + unit['id'])
        return report
    if unit['kind'] == 'expert':
        from .runner import report
        r = report(run)
        complete = r['complete'] == unit['episode_cap']
    else:
        from .evaluation import eval_report
        r = eval_report(run)
        complete = r['complete']
    if not complete:
        raise Blocked('单元缺少完整已提交证据：' + unit['id'])
    return r


def execute_unit(unit, plan):
    from .residual_contract import committed_head
    disk_admission(plan)
    seeds = [x['seed'] for x in plan['initial_states']]
    exists = (ROOT / unit['run'] / 'manifest.json').exists()
    if unit['kind'] == 'expert':
        from .runner import rehearse
        from .specs import TaskSpec
        return rehearse(unit['run'], TaskSpec(**plan['task_spec']), seeds=seeds, render=False, resume=exists,
                        clear_stop=exists, max_seconds=unit['active_cap_seconds'], purpose='research',
                        initial_recipes=plan['initial_states'])
    if unit['kind'] == 'residual_training':
        from .learning import TrainSpec
        from .residual_training import train_residual
        model = next(m for m in plan['models'] if f"{m['arm']}_{m['seed']}" == unit['model'])
        run = inside(unit['run'])
        report = train_residual(run, inside(model['checkpoint']), resume=(run / 'manifest.json').exists(),
                                spec=TrainSpec(**plan['training']), residual=plan['residual'])
        if not report['complete']:
            raise Blocked('P2 head training stopped before its registered update count: ' + report['status'])
        return report
    from .evaluation import evaluate
    model = next(m for m in plan['models'] if f"{m['arm']}_{m['seed']}" == unit['model'])
    return evaluate(unit['run'], model['checkpoint'], seeds, resume=exists,
                    max_seconds=unit['active_cap_seconds'], purpose='research', initial_recipes=plan['initial_states'],
                    execution_steps=unit['execution_steps'], disk_floor_bytes=plan['disk_floor_bytes'],
                    **({'placement_feedback': unit['feedback']} if 'feedback' in unit else {}),
                    **({'attempt_provenance': True} if unit.get('attempt_provenance') else {}),
                    **({'terminal_residual': committed_head(plan)} if unit.get('terminal_residual') else {}))


def dispatch(operation, plan):
    units = plan['units']
    cap, label = plan['active_cap_seconds'], plan.get('stage_label', 'H01')
    for index, unit in enumerate(units):
        verify_request(operation)
        budget = read_json(operation / 'cubeplace_budget.json')
        run = ROOT / unit['run']
        p = read_progress(run)
        if p and p['status'] == 'COMPLETE':
            verify_unit(unit)
            continue
        if should_stop(operation) or budget['session_seconds'] >= plan['active_cap_seconds']:
            status = 'BUDGET_EXHAUSTED' if budget['session_seconds'] >= plan['active_cap_seconds'] else 'PAUSED'
            progress(operation, label, status, index, len(units), elapsed=budget['session_seconds'], budget=cap)
            return
        remaining = max(0., unit['active_cap_seconds'] - durable_elapsed(run))
        if remaining < 1 or budget['session_seconds'] + remaining > plan['active_cap_seconds']:
            progress(operation, label, 'BUDGET_EXHAUSTED', index, len(units), elapsed=budget['session_seconds'], budget=cap)
            return
        try:
            disk_admission(plan)
        except Blocked as exc:
            progress(operation, label, 'PAUSED', index, len(units), elapsed=budget['session_seconds'], budget=cap,
                     error=str(exc), pause_reason='disk_free_below_frozen_floor', unit=unit['id'])
            return
        progress(operation, label, 'RUNNING', index, len(units), elapsed=budget['session_seconds'], budget=cap, unit=unit['id'])
        executed = execute_unit(unit, plan)
        # A committed residual head can return early on resume. In that path the
        # training routine preserves its historical progress snapshot, which may
        # still say RUNNING even though TRAINING_REPORT.json is complete. Promote
        # the unit from the returned receipt before deciding whether to continue
        # to the unassisted closed-loop arm.
        if unit.get('kind') == 'residual_training' and executed.get('complete'):
            progress(run, 'train_residual', 'COMPLETE', executed['updates_run'], executed['updates_requested'],
                     elapsed=executed['elapsed_seconds'], budget=unit['active_cap_seconds'])
        latest = read_progress(run)
        if latest['status'] != 'COMPLETE':
            progress(operation, label, latest['status'], index, len(units), elapsed=read_json(operation / 'cubeplace_budget.json')['session_seconds'],
                     budget=cap, unit=unit['id'], pause_reason=latest.get('pause_reason'))
            return
        verify_unit(unit)
    analysis = results_module(plan)
    result = analysis.analyze(plan)
    analysis.write_results(operation / 'results', plan, result)
    progress(operation, label, 'COMPLETE', len(units), len(units), elapsed=read_json(operation / 'cubeplace_budget.json')['session_seconds'], budget=cap)


def worker(operation):
    import psutil
    from .operator import ACTIVE
    from .runtime import _signal_stop
    operation = inside(operation)
    request = verify_request(operation)
    cap = request['plan'].get('active_cap_seconds', 5400)
    if not ACTIVE.exists() or read_json(ACTIVE).get('operation') != str(operation):
        raise Blocked('H01缺少匹配派发所有者')
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'coordinator'}
    claim = operation / 'coordinator.claim'
    write_json(claim, token)
    write_json(ACTIVE, token, replace=True)
    oldenv = {k: os.environ.get(k) for k in ('MANIPULATION_LAB_STOP', 'MANIPULATION_LAB_RESOURCE_PROFILE', 'MANIPULATION_LAB_HORIZON_PLAN')}
    os.environ['MANIPULATION_LAB_STOP'] = str(operation / 'STOP')
    os.environ.pop('MANIPULATION_LAB_RESOURCE_PROFILE', None)
    os.environ['MANIPULATION_LAB_HORIZON_PLAN'] = str(plan_path_for(request.get('kind', 'cubeplace_horizon')))
    state_path = operation / 'state.json'
    state = {'status': 'STARTING', 'updated_at': time.time()}
    write_json(state_path, state, replace=True)
    ledger = operation / 'cubeplace_budget.json'
    prior = read_json(ledger)['session_seconds'] if ledger.exists() else 0.
    start = time.monotonic()
    ended = threading.Event()
    errors = []
    def meter():
        try:
            while True:
                used = prior + time.monotonic() - start
                write_json(ledger, {'session_seconds': used, 'cap_seconds': cap, 'updated_at': time.time()}, replace=True)
                if used >= cap:
                    _signal_stop.set()
                if ended.wait(.5):
                    write_json(ledger, {'session_seconds': prior + time.monotonic() - start, 'cap_seconds': cap, 'updated_at': time.time()}, replace=True)
                    return
        except Exception as exc:
            errors.append(str(exc))
            _signal_stop.set()
    # Ensure the first ledger exists before dispatch reads it.
    thread = None
    try:
        write_json(ledger, {'session_seconds': prior, 'cap_seconds': cap, 'updated_at': time.time()}, replace=True)
        thread = threading.Thread(target=meter, daemon=True)
        thread.start()
        dispatch(operation, request['plan'])
        if errors:
            raise Blocked('预算记录失败：' + errors[0])
        p = read_progress(operation)
        state.update(status=p['status'], updated_at=time.time())
        if p.get('error'):
            state['error'] = p['error']
    except Exception as exc:
        state.update(status='FAILED', error=f'{type(exc).__name__}: {exc}', updated_at=time.time())
    finally:
        ended.set()
        if thread is not None:
            thread.join()
        if errors:
            state.update(status='FAILED', error='预算记录失败：' + errors[0])
        write_json(state_path, state, replace=True)
        for k, value in oldenv.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        if claim.exists() and read_json(claim) == token:
            claim.unlink()
    return state


def resume(operation):
    import psutil
    from .operator import ACTIVE, _spawn
    from .cubeplace_operation import worker_environment, preserve_interrupted_commits
    from .runtime import archive_dead_worker_lock
    operation = inside(operation)
    request = verify_request(operation)
    cap = request['plan'].get('active_cap_seconds', 5400)
    for filename in ('process.json', 'coordinator.claim'):
        p = operation / filename
        if p.exists() and owner_alive(read_json(p)):
            raise Blocked('原worker仍存活，请等待安全暂停，不会重复启动')
    p = read_progress(operation)
    if p and p['status'] == 'COMPLETE':
        for u in request['plan']['units']:
            verify_unit(u)
        analysis = results_module(request['plan'])
        analysis.write_results(operation / 'results', request['plan'], analysis.analyze(request['plan']))
        return {'status': 'COMPLETE', 'spawned': False, 'operation': str(operation)}
    if (operation / 'cubeplace_budget.json').exists() and read_json(operation / 'cubeplace_budget.json')['session_seconds'] >= cap:
        raise Blocked(f'原{cap/60:g}分钟预算已耗尽；恢复不能扩大预算')
    if (PROJECT / '.runtime/campaign.lock').exists() or (PROJECT / 'STOP').exists():
        raise Blocked('主线独占任务/STOP仍有效，请等待；不会改动其他任务')
    disk_admission(request['plan'])
    resource_policy(request['plan'])
    lock = ROOT / '.runtime/worker.lock'
    if lock.exists():
        token = read_json(lock)
        allowed = {str(inside(u['run'])) for u in request['plan']['units']}
        if token.get('run') not in allowed or owner_alive(token):
            raise Blocked('运行锁属于活跃/其他任务')
        archive_dead_worker_lock(token['run'])
    if ACTIVE.exists():
        token = read_json(ACTIVE)
        if token.get('operation') != str(operation) or owner_alive(token):
            raise Blocked('其他operation持有控制锁')
        ACTIVE.rename(operation / f'dead_active_{time.time_ns()}.json')
    claim = operation / 'coordinator.claim'
    if claim.exists():
        claim.rename(operation / f'dead_claim_{time.time_ns()}.json')
    preserve_interrupted_commits(operation, request['plan'])
    if (operation / 'STOP').exists():
        (operation / 'STOP').unlink()
    token = {'operation': str(operation), 'pid': os.getpid(), 'created': psutil.Process().create_time(), 'role': 'dispatch'}
    write_json(ACTIVE, token)
    try:
        return _spawn(operation, python=ROOT / '.venv-train/Scripts/python.exe', env=worker_environment())
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise
