"""G05 development evaluation: teacher baseline and every registered student arm.

What this phase registers, and what it refuses to do:

* one fresh reset window, materialized at evaluation time, shared by the teacher
  baseline and every candidate (`evaluation.reset_window`);
* the same five spatial conditions, the same success predicate, the same
  1000-step cap and the same one-attempt-per-reset accounting for all models;
* all four arm/seed pairs plus the paired teacher - never "the best student";
* role-gated dispatch: the teacher needs only ``evaluate-fixed-models``, a
  student arm additionally needs ``evaluate-compact-student``.

Phases: ``latency`` then ``quality`` then ``report``, each bounded by the shared
budget ledger and stoppable through the run's own ``STOP`` file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

PROTOCOL_PATH = Path(__import__('os').environ.get(
    'G05_PROTOCOL_PATH', str(ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json')))
#: Where this round writes. The historical G05 round's directory is the default so
#: nothing changes for the frozen protocol; the G05R serving-repair round sets
#: ``G05_RESULTS_DIR`` so it can never overwrite the G05-F report.
LEGACY_RESULTS_DIR = ROOT / 'reports/deployment_direction_20261003'
RESULTS_DIR = Path(__import__('os').environ.get('G05_RESULTS_DIR', str(LEGACY_RESULTS_DIR)))
#: The structure probe measures the architecture, which the repair does not change,
#: so it keeps resolving to the frozen measurement regardless of the output dir.
STRUCTURE_PROBE_PATH = LEGACY_RESULTS_DIR / 'G05_STRUCTURE_PROBE.json'
REPORT_NAME = __import__('os').environ.get('G05_REPORT_NAME', 'G05_DEVELOPMENT_REPORT.json')
#: Forensic replay mode. The serving repair's first question is narrow: on the
#: *same* resets G05-F used, does re-scoring the frozen checkpoints under the
#: repaired contract change the 0/125? That is a debugging experiment, so it runs
#: with the consumed base and is labelled everywhere; it is never an estimate.
FORENSIC = __import__('os').environ.get('G05_FORENSIC') == '1'
RESET_BASE_OVERRIDE = __import__('os').environ.get('G05_RESET_BASE')
AUTHORIZATION_PHASES = {'latency': 'benchmark-latency', 'quality': 'evaluate-fixed-models'}


def effective_reset_base(protocol):
    if RESET_BASE_OVERRIDE:
        return int(RESET_BASE_OVERRIDE)
    return int(protocol['evaluation']['reset_window']['env_reset_base'])


def write_json(path, payload):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_protocol_and_digest():
    from research.deployment_efficiency import g05_protocol as protocol_mod
    doc = protocol_mod.load_protocol(PROTOCOL_PATH)
    return doc, protocol_mod.protocol_digest(doc)


def run_root_for(digest, root=ROOT):
    return Path(root) / f'runs/g05_eval_{digest[:12]}'


AMENDMENT_PATH = Path(__import__('os').environ.get(
    'G05_AMENDMENT_PATH',
    str(RESULTS_DIR / 'G05_OPERATIONAL_AMENDMENT_20261004.json')))


def amended_candidate_run(arm, seed, root=ROOT, amendment_path=None):
    """Resolve a training run pinned by the registered operational amendment.

    The G05-F dispatch repaired a defect inside the source closure, which
    changed the protocol digest while the four registered training runs were
    already completed and frozen under the original digest. The amendment pins
    each run by directory, RESULT.json sha256 and training identity hash; any
    mismatch refuses the evaluation instead of guessing. Returns None when no
    amendment is registered, in which case runs resolve by digest-keyed path.
    """
    amendment_path = Path(amendment_path) if amendment_path else AMENDMENT_PATH
    if not amendment_path.is_file():
        return None
    from research.deployment_efficiency.g05_protocol import sha256_file
    amendment = read_json(amendment_path)
    entry = (amendment.get('candidates') or {}).get(f'{arm}_seed{seed}')
    if not entry:
        raise SystemExit(f'{arm} seed {seed}: the registered operational amendment '
                         'does not pin this candidate; refusing to evaluate')
    if entry.get('trained_under_digest') != amendment.get('original_digest'):
        raise SystemExit(f'{arm} seed {seed}: amendment entry is not bound to the '
                         "amendment's original digest")
    run = Path(root) / entry['run']
    result_path = run / 'RESULT.json'
    if not result_path.is_file():
        raise SystemExit(f'{arm} seed {seed}: amended run has no RESULT.json at {run}')
    if sha256_file(result_path) != entry.get('result_sha256'):
        raise SystemExit(f'{arm} seed {seed}: RESULT.json sha256 does not match the '
                         'pinned amendment value; refusing to evaluate')
    result = read_json(result_path)
    if result.get('identity_hash') != entry.get('identity_hash'):
        raise SystemExit(f'{arm} seed {seed}: training identity_hash does not match '
                         'the pinned amendment value; refusing to evaluate')
    return run


def candidate_checkpoints(protocol, digest, root=ROOT):
    """Resolve the best committed checkpoint of every registered arm/seed pair.

    Runs are digest-keyed; a registered operational amendment may pin runs that
    were trained under the original digest before a closure repair changed it.
    """
    from research.deployment_efficiency import g05_student as student_mod
    resolved = {}
    for arm in ('BC_ONLY', 'DISTILLED'):
        for seed in protocol['training']['seeds']:
            run = amended_candidate_run(arm, seed, root)
            if run is None:
                run = Path(root) / f'runs/g05_{arm.lower()}_seed{seed}_{digest[:12]}'
            result_path = run / 'RESULT.json'
            if not result_path.is_file():
                raise SystemExit(f'{arm} seed {seed}: no RESULT.json at {run}; every '
                                 'registered arm/seed pair must be trained before the '
                                 'evaluation round may start')
            result = read_json(result_path)
            checkpoint = (result.get('best') or {}).get('checkpoint')
            if not checkpoint:
                raise SystemExit(f'{arm} seed {seed}: RESULT.json has no selected checkpoint')
            student_mod.verify_checkpoint(checkpoint)
            resolved[f'{arm}_seed{seed}'] = {'checkpoint': str(checkpoint),
                                             'updates': result.get('updates'),
                                             'training_identity': result.get(
                                                 'identity_hash')}
    return resolved


def build_units(protocol, digest, *, reset_base=None):
    """The frozen quality plan: teacher baseline plus every registered arm/seed."""
    from research.deployment_efficiency import execution
    conditions = protocol['evaluation']['conditions']
    resets = int(protocol['evaluation']['shared_base_resets'])
    base = int(reset_base) if reset_base is not None \
        else int(protocol['evaluation']['reset_window']['env_reset_base'])
    models = ['teacher_ddpm100'] + list(protocol['evaluation']['roles']['candidates'])
    units = []
    for model in models:
        for condition in conditions:
            for offset in range(resets):
                reset_seed = base + offset
                inference_seed = 1000000 + reset_seed
                units.append({
                    'unit_id': execution.unit_id(protocol['protocol_id'], model, condition,
                                                 reset_seed),
                    'model_id': model,
                    'condition': condition,
                    'reset_seed': reset_seed,
                    'inference_seed': inference_seed,
                    'role': 'baseline' if model == 'teacher_ddpm100' else 'candidate',
                    'serving_variant': 'diffusion' if model == 'teacher_ddpm100'
                                       else 'compact_student',
                })
    return units


def required_actions(unit):
    return (AUTHORIZATION_PHASES['quality'],) if unit['role'] == 'baseline' \
        else (AUTHORIZATION_PHASES['quality'], 'evaluate-compact-student')


class TeacherRollout:
    """Closed-loop teacher episodes through the verified serving path."""

    def __init__(self, backend, rows):
        self.backend = backend
        self.rows = rows
        self.calls = 0
        from research.deployment_efficiency.g03_runner import build_job
        self.build_job = build_job

    def episode(self, unit, max_steps=1000):
        # build_job consumes the registered quality unit itself (serving_variant,
        # condition id, reset_seed, inference_seed) and emits the RC0-verified job
        # contract; hand-building a job-shaped dict here crashed with a KeyError
        # on the first teacher episode of the first real dispatch.
        job = self.build_job(unit, self.rows, max_steps)
        self.backend.load('diffusion')
        row, _arrays = self.backend.episode(job, max_steps)
        self.calls += 1
        return _row_to_outcome(row)


class StudentRollout:
    """Closed-loop compact-student episodes with the served history contract."""

    def __init__(self, backend, protocol, contract, checkpoint, device='cuda'):
        from research.deployment_efficiency.g05_rollout import StudentPolicyServer, rollout
        self.backend = backend
        self.protocol = protocol
        self.contract = contract
        self.server = StudentPolicyServer(protocol, contract, checkpoint, device=device)
        self.calls = 0
        self.rollout = rollout

    def episode(self, unit, max_steps=1000):
        condition = next(row for row in _condition_rows() if row['id'] == unit['condition'])
        row = self.rollout(self.backend, self.server,
                           dict(unit, condition_row=condition), max_steps=max_steps)
        self.calls += 1
        return _row_to_outcome(row)


def _row_to_outcome(row):
    return {'success': bool(row['success']),
            'failure_type': None if row['success'] else
            ('timeout' if row.get('timeout') else 'predicate_not_met'),
            'steps': int(row['steps']),
            'valid': bool(row['valid']),
            'initial_success': bool(row['initial_success']),
            'timeout': bool(row.get('timeout')),
            'final_dxy': float(row['final_dxy']),
            'final_yaw_error_deg': float(row['final_yaw_error_deg']),
            'wall_s': float(row['wall_s']),
            'latency_ms_p50': row.get('latency_ms_p50'),
            'latency_ms_p95': row.get('latency_ms_p95')}


def _condition_rows():
    from research.deployment_efficiency.g05_rollout import conditions
    return conditions()


def _materialize_resets(backend, protocol, run):
    """Materialize the registered fresh resets with the model-independent rule."""
    rows = _condition_rows()
    home = next(row for row in rows if row['id'] == 'home')
    base = effective_reset_base(protocol)
    wanted = int(protocol['evaluation']['shared_base_resets'])
    resets, substituted = [], []
    seed = base
    while len(resets) < wanted:
        observation = backend.reset(home, seed)
        truth = backend.truth(observation)
        block = backend.env.model.body('T_block').id
        contacts = sum(1 for index in range(backend.env.data.ncon)
                       if block in (backend.env.data.contact[index].geom1,
                                    backend.env.data.contact[index].geom2))
        if truth['dxy'] <= 0.015 or truth['yaw_error_deg'] <= 5 or contacts:
            substituted.append({'seed': seed, 'dxy': round(truth['dxy'], 4),
                                'yaw_error_deg': round(truth['yaw_error_deg'], 2),
                                'block_contacts': contacts})
        else:
            resets.append({'seed': seed, 'initial_dxy': round(truth['dxy'], 4),
                           'initial_yaw_error_deg': round(truth['yaw_error_deg'], 2),
                           'observation_id': f'reset_{seed}_frame_0000'})
        seed += 1
        if seed > base + 200:
            raise RuntimeError('could not materialize the registered resets in 200 seeds')
    payload = {'count': len(resets), 'registered_base': base,
               'forensic_replay': FORENSIC,
               'seed_window': [resets[0]['seed'], resets[-1]['seed']],
               'validity_rule': 'initial dxy > 0.015 m and yaw error > 5 deg and zero '
                                'block contacts; model-independent',
               'substituted': substituted, 'resets': resets}
    write_json(Path(run) / 'RESETS_MATERIALIZED.json', payload)
    return payload


def cmd_latency(args):
    from research.deployment_efficiency import execution, g05_probe
    from research.deployment_efficiency.g05_contract import NormalizationContract
    from spatial.backend import RealBackend
    protocol, digest = load_protocol_and_digest()
    run = Path(args.run) if args.run else run_root_for(digest)
    auth = read_json(run / 'authorization.json')
    cap = execution.check_authorization(auth, action='benchmark-latency',
                                        protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap)
    contract = NormalizationContract.from_protocol(protocol)
    from research.deployment_efficiency.g05_train import _gpu_telemetry
    backend = None
    started = time.monotonic()
    try:
        backend = RealBackend('cuda')
        reset_payload = _materialize_resets(backend, protocol, run)
        rows = _condition_rows()
        home = next(row for row in rows if row['id'] == 'home')
        observations = []
        for item in reset_payload['resets']:
            observations.append(backend.reset(home, item['seed']))
        summary = {'schema': 'g05-latency-report-v1',
                   'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   'telemetry': _gpu_telemetry(),
                   'observation_count': len(observations),
                   'models': {}}
        checkpoints = candidate_checkpoints(protocol, digest)
        for name, record in sorted(checkpoints.items()):
            from research.deployment_efficiency.g05_rollout import (
                StudentPolicyServer,
                measure_student_latency,
            )
            server = StudentPolicyServer(protocol, contract, record['checkpoint'])
            measured = measure_student_latency(server, observations, protocol=protocol,
                                               observations=observations)
            summary['models'][name] = {'checkpoint': record['checkpoint'],
                                       'latency': measured}
            del server
        write_json(run / 'LATENCY_REPORT.json', summary)
        budget.charge('benchmark-latency', time.monotonic() - started)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    finally:
        if backend is not None:
            backend.close()


def cmd_quality(args):
    from research.deployment_efficiency import execution
    from research.deployment_efficiency.g05_contract import NormalizationContract
    from spatial.backend import RealBackend
    protocol, digest = load_protocol_and_digest()
    run = Path(args.run) if args.run else run_root_for(digest)
    auth = read_json(run / 'authorization.json')
    if args.include_students:
        cap = execution.check_authorization(auth, action='evaluate-compact-student',
                                            protocol_digest=digest, run_root=run)
    else:
        cap = execution.check_authorization(auth, action='evaluate-fixed-models',
                                            protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap)
    contract = NormalizationContract.from_protocol(protocol)
    units = build_units(protocol, digest, reset_base=effective_reset_base(protocol))
    if not args.include_students:
        units = [unit for unit in units if unit['role'] == 'baseline']
    write_json(run / 'DISPATCH_ORDER.json', {
        'order': 'model_major_teacher_first',
        'forensic_replay': FORENSIC,
        'reset_base': effective_reset_base(protocol),
        'models': ['teacher_ddpm100'] + ([model for model in
                                          protocol['evaluation']['roles']['candidates']]
                                         if args.include_students else []),
        'decided_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    checkpoints = candidate_checkpoints(protocol, digest) if args.include_students else {}
    backend = None
    completed = 0
    try:
        backend = RealBackend('cuda')
        rows = _condition_rows()
        executor = None
        current_model = None
        for unit in units:
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'phase': 'quality', 'completed': completed})
                break
            if budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json', {'completed': completed})
                break
            for action in required_actions(unit):
                execution.check_authorization(auth, action=action,
                                              protocol_digest=digest, run_root=run)
            if execution.valid_receipt(run, unit['unit_id']) is not None:
                completed += 1
                continue
            if unit['model_id'] != current_model:
                if unit['role'] == 'baseline':
                    executor = TeacherRollout(backend, rows)
                else:
                    executor = StudentRollout(backend, protocol, contract,
                                              checkpoints[unit['model_id']]['checkpoint'])
                current_model = unit['model_id']
            started = time.monotonic()
            outcome = executor.episode(unit)
            outcome.pop('latency_ms_p50', None)
            outcome.pop('latency_ms_p95', None)
            budget.charge(f"episode:{unit['model_id']}", time.monotonic() - started)
            execution.commit_receipt(run, unit['unit_id'],
                                     {'kind': 'quality',
                                      'protocol_id': protocol['protocol_id'],
                                      'executor': 'real_mujoco_pusht',
                                      'forensic_replay': FORENSIC,
                                      'reset_base': effective_reset_base(protocol),
                                      **unit, **outcome})
            completed += 1
            write_json(run / 'heartbeat.json', {
                'status': 'RUNNING', 'phase': 'quality', 'completed': completed,
                'expected': len(units), 'model': unit['model_id'],
                'condition': unit['condition'],
                'budget_spent_s': round(budget.state['spent_seconds'], 1),
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f"g05 quality {completed}/{len(units)} {unit['model_id']} "
                  f"{unit['condition']} seed={unit['reset_seed']} "
                  f"success={outcome['success']}", flush=True)
        return 0
    finally:
        if backend is not None:
            backend.close()


def cmd_report(args):
    from research.deployment_efficiency import analysis, g05_report, g05_protocol
    protocol, digest = load_protocol_and_digest()
    run = Path(args.run) if args.run else run_root_for(digest)
    valid, _corrupt = analysis.collect_receipts(run)
    bodies = [body for body in valid.values() if body.get('kind') == 'quality']
    units = build_units(protocol, digest)
    source_drift = g05_protocol.check_source_closure(protocol['source_closure'])
    from research.deployment_efficiency.g05_contract import verify_teacher_files
    teacher_drift = verify_teacher_files(protocol, g05_protocol.sha256_file)
    latency_report = read_json(run / 'LATENCY_REPORT.json') \
        if (run / 'LATENCY_REPORT.json').is_file() else {}
    latency_by_model = {name: record['latency']
                        for name, record in (latency_report.get('models') or {}).items()}
    probe_path = STRUCTURE_PROBE_PATH
    probe = read_json(probe_path) if probe_path.is_file() else None
    size_by_model = {}
    if probe is not None:
        size = dict(probe['size'])
        size['peak_vram_bytes'] = (probe.get('peak_vram') or {}).get('peak_allocated_bytes')
        for model in protocol['evaluation']['roles']['candidates']:
            size_by_model[model] = dict(size)
    report = g05_report.build_report(
        protocol, bodies=bodies, expected_units=units,
        latency_by_model=latency_by_model, size_by_model=size_by_model,
        source_drift=source_drift, teacher_drift=teacher_drift,
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        run_identity={'run': str(run), 'protocol_digest': digest,
                      'conditions': list(protocol['evaluation']['conditions'])},
        probing_verdict=(probe or {}).get('budget_verdict'))
    report['structure_probe_source'] = str(probe_path) if probe is not None else None
    report['forensic_replay'] = {
        'active': bool(FORENSIC),
        'reset_base': effective_reset_base(protocol),
        'consumed_window': (protocol['evaluation'].get('forensic_replay') or {}).get('window'),
        'interpretation_bounds': (
            'this round re-scores the frozen checkpoints on the resets G05-F consumed; it '
            'is a before/after debugging experiment, not a development estimate and not a '
            'confirmation. The registered development window for the repair round is the '
            'fresh disjoint base in evaluation.reset_window.'
            if FORENSIC else
            'this round is the registered development estimate on a fresh disjoint window'),
    }
    written = g05_report.write_report(RESULTS_DIR / REPORT_NAME, report, protocol)
    print(g05_report.summarize(written))
    verdict = written['gate_result']['verdict']
    return 4 if verdict != 'G05_DEV_GATE_PASS' else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    latency = sub.add_parser('latency')
    latency.add_argument('--run', default=None)
    latency.set_defaults(func=cmd_latency)
    quality = sub.add_parser('quality')
    quality.add_argument('--run', default=None)
    quality.add_argument('--include-students', action='store_true')
    quality.set_defaults(func=cmd_quality)
    report = sub.add_parser('report')
    report.add_argument('--run', default=None)
    report.set_defaults(func=cmd_report)
    units = sub.add_parser('plan')
    units.set_defaults(func=lambda a: _print_plan() and 0)
    args = parser.parse_args(argv)
    if not getattr(args, 'command', None):
        parser.print_help()
        return 0
    return args.func(args) or 0


def _print_plan():
    protocol, digest = load_protocol_and_digest()
    units = build_units(protocol, digest)
    print(json.dumps({'digest': digest, 'units': len(units),
                      'models': sorted({unit['model_id'] for unit in units}),
                      'conditions': protocol['evaluation']['conditions'],
                      'resets': protocol['evaluation']['shared_base_resets'],
                      'reset_base': protocol['evaluation']['reset_window'][
                          'env_reset_base']}, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
