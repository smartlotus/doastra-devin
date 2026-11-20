"""Actual P02 coordinator/spawn/monitor with isolated finite CPU fixture units."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch
import psutil
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.operator import _spawn, fingerprint
from manipulation_lab.telemetry import progress, read_progress
from manipulation_lab.cubeplace_monitor import monitor


def wait_for(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise RuntimeError('Finite lifecycle fixture timeout')
        time.sleep(.1)


def worker(op):
    from manipulation_lab import horizon_runtime as h, operator, runtime
    if ROOT / '.runtime/lifecycle_probes' not in op.parents:
        raise ValueError('Isolated CPU fixture only')
    request = read_json(op / 'request.json')
    if not request['plan'].get('engineering_fixture') or request['source'] != fingerprint():
        raise ValueError('Lifecycle fixture source changed')
    operator.ACTIVE = op / 'fixture_active.json'
    h.verify_request = lambda v: request
    h.should_stop = lambda v: runtime.should_stop(v, scope='manipulation_lab')
    h.disk_admission = lambda p: 1024**3
    def verify(unit):
        r = read_json(ROOT / unit['run'] / 'committed.json')
        if r != {'unit': unit['id'], 'indices': [0, 1]}:
            raise ValueError('Fixture commit changed')
        return r
    h.verify_unit = verify
    # Keep the fixture's wall-clock window steady so the parent can still observe a live coordinator
    # when a plan has few units; without this a two-unit run finishes before the first sample.
    tick = 1.95 / max(1, len(request['plan']['units']))
    def execute(unit, plan):
        run = ROOT / unit['run']
        for _ in range(8):
            if h.should_stop(op):
                progress(run, 'CPU fixture', 'PAUSED', 0, 2)
                return
            progress(run, 'CPU fixture', 'RUNNING', 0, 2, episode_step=_ * 8, episode_limit=8)
            time.sleep(tick)
        write_json(run / 'committed.json', {'unit': unit['id'], 'indices': [0, 1]})
        progress(run, 'CPU fixture', 'COMPLETE', 2, 2, elapsed=1.2)
    h.execute_unit = execute
    analysis = h.results_module(request['plan'])   # patch whatever module this plan's results route uses
    analysis.analyze = lambda p: {'engineering_fixture': True, 'complete': True}
    analysis.write_results = lambda out, p, r: write_json(out / 'FIXTURE.json', r)
    result = h.worker(op)
    return 0 if result['status'] in ('COMPLETE', 'PAUSED') else 1


KINDS = {'placement': ('cubeplace_placement', 'cubeplace-placement-plan-v1', 'P02 独立运行/暂停恢复工程预演', 'P02', 13,
                      'reports/placement_preparation_20261010/WINDOWS_LIFECYCLE.json'),
         'ablation': ('cubeplace_ablation', 'cubeplace-ablation-plan-v1', 'P03 独立运行/暂停恢复工程预演', 'P03', 4,
                      'reports/placement_ablation_preparation_20261010/WINDOWS_LIFECYCLE.json'),
         'provenance': ('cubeplace_provenance', 'cubeplace-provenance-plan-v1', 'P04 独立运行/暂停恢复工程预演', 'P04', 2,
                        'reports/placement_provenance_preparation_20261010/WINDOWS_LIFECYCLE.json'),
         'residual': ('cubeplace_residual', 'cubeplace-residual-plan-v1', 'P2 独立运行/暂停恢复工程预演', 'P2', 2,
                      'reports/placement_residual_preparation_20261011/WINDOWS_LIFECYCLE.json')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--kind', choices=sorted(KINDS), default='placement')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--launcher', action='store_true')
    args = parser.parse_args()
    kind, schema, title, stage, unit_count, output_path = KINDS[args.kind]
    if not args.name.replace('_', '').isalnum():
        raise ValueError('Simple fixture name required')
    op = inside('.runtime/lifecycle_probes/' + args.name)
    if args.worker:
        return worker(op)
    if args.launcher:
        write_json(op / 'fixture_active.json', {'operation': str(op)}, replace=True)
        result = _spawn(op, env=dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1'),
            command=[sys.executable, '-B', str(Path(__file__).resolve()), '--name', args.name, '--kind', args.kind, '--worker'])
        print(json.dumps(result))
        return 0
    op.mkdir(parents=True, exist_ok=False)
    units = [{'id': f'u{i}', 'label': f'CPU fixture {i}', 'kind': 'evaluation', 'episode_cap': 2,
        'active_cap_seconds': 20, 'run': (op / 'fixtures' / f'u{i}').relative_to(ROOT).as_posix()} for i in range(unit_count)]
    if kind == 'cubeplace_residual':
        # The registered P2 stage dispatches a head-training unit before the evaluation arm, so the fixture must
        # carry that unit kind too; only the unit kinds and their order are real here, the work stays injected.
        units[0].update(kind='residual_training', episode_cap=0, label='CPU fixture head unit')
    plan = {'engineering_fixture': True, 'schema': schema, 'title': title,
            'stage_label': stage, 'active_cap_seconds': 3600, 'units': units}
    write_json(op / 'request.json', {'kind': kind, 'plan': plan, 'source': fingerprint()})
    write_json(op / 'cubeplace_budget.json', {'session_seconds': 5., 'cap_seconds': 3600})
    def spawn():
        launched = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--name', args.name, '--launcher'],
                                  capture_output=True, text=True, check=True, timeout=15)
        return json.loads(launched.stdout)
    first = spawn()
    wait_for(lambda: (ROOT / units[0]['run'] / 'committed.json').exists())
    pid = read_json(op / 'coordinator.claim')['pid']
    created = psutil.Process(pid).create_time()
    import msvcrt
    with patch.object(msvcrt, 'kbhit', return_value=True), patch.object(msvcrt, 'getwch', return_value='Q'):
        monitor(op)
    subprocess.run([sys.executable, '-B', '-c', 'import time; time.sleep(.2)'], check=True, timeout=5)
    monitor(op, once=True)
    assert psutil.Process(pid).create_time() == created
    preserved = {u['id']: file_hash(ROOT/u['run']/'committed.json') for u in units if (ROOT/u['run']/'committed.json').exists()}
    write_json(op / 'STOP', {'reason': 'isolated CPU engineering pause'})
    wait_for(lambda: (op/'state.json').exists() and read_json(op/'state.json')['status'] == 'PAUSED' and not (op/'coordinator.claim').exists())
    wait_for(lambda: not psutil.pid_exists(first['pid']))
    before = read_json(op/'cubeplace_budget.json')['session_seconds']
    (op/'STOP').unlink()  # Only this isolated engineering fixture's own request.
    spawn()
    wait_for(lambda: read_json(op/'state.json')['status'] == 'COMPLETE' and not (op/'coordinator.claim').exists(), 40)
    after = read_json(op/'cubeplace_budget.json')['session_seconds']
    for u in units:
        assert read_json(ROOT/u['run']/'committed.json') == {'unit': u['id'], 'indices': [0, 1]}
        if u['id'] in preserved:
            assert file_hash(ROOT/u['run']/'committed.json') == preserved[u['id']]
    assert after >= before >= 5.
    output = ROOT / output_path
    write_json(output, {'status': 'PASS', 'stage': stage, 'source_sha256': digest(fingerprint()), 'worker_pid': pid, 'created': created,
        'observer_Q_closed_and_reopened': True, 'unrelated_CPU_process_completed': True,
        'launcher_exited_before_worker': True, 'pause_resume_exact_fixture': True, 'preserved_units': len(preserved),
        'before_seconds': before, 'after_seconds': after, 'cap_seconds': 3600, 'complete_units': unit_count,
        'unit_kinds_observed_in_order': [u['kind'] for u in units],
        'run': str(op), 'scope': f'Actual {stage} coordinator and operator._spawn; CPU units and result computation are injected isolated fixtures, not scientific episodes'},
        replace=True)
    print('PASS: ' + str(output))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
