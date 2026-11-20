"""L1_RC0_FRAME_PILOT_V1 operations dispatcher — the BAT-facing campaign entrance.

Mirrors the proven V3 operations contract (`scripts/l1_visual_shift_v3_operations.py`):
detached single worker, serial GPU phases, STOP at unit boundaries, idempotent re-entry
(completed training jobs and evaluation cells are skipped on every click), authorization
marker required for Start/Resume/Prefix, Prepare/Status are CPU-only and always allowed.
No competing state writer: campaign progress stays in each unit's own receipts
(train_state/terminal/prefix_state/gate.json); this module only records operation
requests and a status view.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from research.generalization import execution_control  # noqa: E402
from research.generalization import rc0_protocol as protocol  # noqa: E402
from spatial.control import Controller, process_alive, process_identity, safe_json  # noqa: E402
from spatial.core import file_hash, inside, write_json  # noqa: E402
from spatial.runtime import Paused  # noqa: E402

CONFIG = ROOT / 'configs/generalization/l1_rc0_v1.json'
AUTH_MARKER = ROOT / 'reports/l1_model_master_20260929/LAUNCH_AUTHORIZATION_RC0.json'
DETACHED_FLAGS = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)


def now():
    return dt.datetime.now().isoformat(timespec='seconds')


def load_cfg():
    return protocol.load_config(CONFIG)


def target_run(cfg=None):
    cfg = cfg or load_cfg()
    return ROOT / ('runs/l1_rc0_' + protocol.protocol_digest(cfg)[:12])


def check_request(request):
    cfg = load_cfg()
    if request['config_hash'] != file_hash(CONFIG):
        raise RuntimeError('the frozen RC0 config changed after dispatch')
    execution_control.require_authorized(AUTH_MARKER, request['action'],
                                         request['protocol_digest'],
                                         cfg['budget']['total_active_hours_cap'],
                                         run_root=request['run'])


def training_is_complete(job_run, expected_updates=5000):
    terminal = job_run / 'terminal.json'
    if not terminal.is_file():
        return False
    result = safe_json(terminal)
    if result.get('status') != 'COMPLETE' or int(result.get('updates', -1)) != expected_updates:
        return False
    return (job_run / 'checkpoints' / f'step_{expected_updates:06d}').is_dir()


def _head_revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return 'unknown'


def _jobs_hash(directory):
    path = Path(directory) / 'jobs.json'
    if not path.is_file():
        return None
    from spatial.core import digest

    return digest(json.loads(path.read_text(encoding='utf-8-sig')))


def dispatch(resume=False, prefix_only=False):
    cfg = load_cfg()
    digest = protocol.protocol_digest(cfg)
    run = target_run(cfg)
    action = 'timing_prefix' if prefix_only else 'full_pilot'
    controller = Controller(ROOT)
    with controller.dispatch_lock():
        if controller.active():
            raise RuntimeError('an existing project worker or launch request is active')
        authorization = execution_control.require_authorized(
            AUTH_MARKER, action, digest, cfg['budget']['total_active_hours_cap'],
            run_root=str(run))
        if not (run / 'FREEZE.json').is_file():
            raise RuntimeError(f'{run} is not frozen; run Prepare first')
        frozen = safe_json(run / 'FREEZE.json')
        if frozen.get('protocol_digest') != digest:
            raise RuntimeError('the frozen manifest does not match the current RC0 digest')
        ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
        headroom = execution_control.assert_within_cap(
            ledger, cfg['budget']['total_active_hours_cap'],
            stage='resume' if resume else 'start')
        if not resume and (run / 'state.json').exists():
            raise RuntimeError(f'{run} already has state from an earlier attempt; inspect it '
                               f'and use Resume, which will not reuse a stale status file')
        operation = controller.operations / ('l1rc0_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S')
                                             + '_' + uuid.uuid4().hex[:8])
        request = {'command': 'l1-rc0-frame-pilot', 'action': action, 'run': str(run),
                   'config': str(CONFIG), 'config_hash': file_hash(CONFIG),
                   'protocol_digest': digest, 'resume': bool(resume),
                   'prefix_only': bool(prefix_only), 'authorization': authorization,
                   'ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                          'entities': ledger['entities_counted']},
                   'headroom_hours': headroom['remaining_hours'], 'requested_at': now(),
                   'git_commit': _head_revision()}
        write_json(operation / 'request.json', request)
        write_json(operation / 'reservation.json',
                   {'at': time.time(), 'owner': process_identity(os.getpid())})
        with (operation / 'supervisor.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                      '--worker', str(operation)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT,
                                     creationflags=DETACHED_FLAGS, close_fds=True)
        write_json(operation / 'worker_identity.json', process_identity(child.pid))
        return {'operation': str(operation), 'worker': process_identity(child.pid),
                'run': str(run), 'action': action,
                'headroom_hours': headroom['remaining_hours']}


def run_worker(operation):
    operation = inside(ROOT, operation)
    request = safe_json(operation / 'request.json')
    if not request.get('run'):
        raise RuntimeError('an RC0 worker requires a request.json with an explicit run')
    check_request(request)
    cfg = load_cfg()
    run = Path(request['run'])
    owner = process_identity(os.getpid())
    state = {'status': 'RUNNING', 'updated': now(), 'supervisor': owner, 'run': str(run),
             'protocol_digest': request['protocol_digest'], 'action': request['action'],
             'git_commit': request.get('git_commit')}

    def emit(phase, child=None, error=None):
        value = dict(state, status=phase, updated=now(), child=child)
        if error:
            value['error'] = error
        write_json(run / 'state.json', value, overwrite=True)
        write_json(operation / 'status.json', value, overwrite=True)

    def stopped():
        return (operation / 'STOP').exists() or (ROOT / 'STOP').exists()

    def wait_for_idle_gpu():
        deadline = time.monotonic() + 600
        while True:
            if stopped():
                raise Paused('operator STOP while waiting for the GPU')
            verdict = execution_control.gpu_ownership()
            if not verdict['busy']:
                return verdict
            if time.monotonic() >= deadline:
                raise RuntimeError(f'GPU still owned after the wait: {verdict}')
            emit('WAITING_GPU', error=f'{verdict["state"]}: '
                                      f'{verdict.get("foreign_pids") or verdict.get("reason")}')
            time.sleep(5)

    def phase(name, script, arguments):
        if stopped():
            raise Paused('operator STOP; downstream phases were not started')
        check_request(request)
        ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
        execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                            stage=name)
        wait_for_idle_gpu()
        log = operation / f'{name}_{uuid.uuid4().hex[:8]}.log'
        with log.open('xb') as handle:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'scripts' / script),
                                      *arguments], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT,
                                     creationflags=DETACHED_FLAGS)
            identity = process_identity(child.pid)
            last = 0.0
            while child.poll() is None:
                if time.monotonic() - last > 5:
                    emit(name, identity)
                    last = time.monotonic()
                time.sleep(.5)
        if stopped():
            raise Paused('operator STOP acknowledged at the existing boundary')
        if child.returncode != 0:
            raise RuntimeError(f'{name} exited {child.returncode}; inspect {log}')
        return log

    try:
        emit('CHECKING')
        if request['resume']:
            lock = safe_json(ROOT / '.runtime/campaign.lock')
            if lock and process_alive(lock):
                raise RuntimeError('a live project lock still exists; nothing was deleted')
            if (ROOT / 'STOP').exists():
                (ROOT / 'STOP').unlink()
        if stopped():
            raise Paused('operator STOP')
        jobs = protocol.training_jobs(cfg)
        cells = protocol.evaluation_cells(cfg)
        minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
        if request['prefix_only']:
            for job in jobs:
                if job['optimizer_seed'] != cfg['optimizer_seeds'][0]:
                    continue                      # the prefix covers the first arm pair only
                if (ROOT / job['run'] / 'prefix_state.json').is_file():
                    continue                      # idempotent re-entry
                if stopped():
                    raise Paused('operator STOP before the next prefix job')
                phase(f"PREFIX_{job['arm']}_{job['optimizer_seed']}", 'l1_rc0_train.py',
                      ['--arm', job['arm'], '--seed', str(job['optimizer_seed']),
                       '--prefix-only'])
        else:
            for job in jobs:
                if training_is_complete(ROOT / job['run'], job['final_step']):
                    continue                      # idempotent re-entry
                if stopped():
                    raise Paused('operator STOP before the next training job')
                phase(f"TRAIN_{job['arm']}_{job['optimizer_seed']}", 'l1_rc0_train.py',
                      ['--arm', job['arm'], '--seed', str(job['optimizer_seed'])])
            for cell in cells:
                directory = ROOT / cell['run']
                skip, _reasons = execution_control.gate_is_complete(
                    directory, cell, _jobs_hash(directory), minimum_valid)
                if skip:
                    continue                      # idempotent re-entry
                if stopped():
                    raise Paused('operator STOP before the next evaluation cell')
                phase(f"EVAL_{cell['arm']}_{cell['optimizer_seed']}_{cell['condition']}",
                      'l1_rc0_eval.py',
                      ['--arm', cell['arm'], '--seed', str(cell['optimizer_seed']),
                       '--condition', cell['condition']])
        emit('COMPLETE')
        return 0
    except Paused as exc:
        emit('PAUSED', error=str(exc))
        return 3
    except Exception as exc:
        emit('FAILED', error=f'{type(exc).__name__}: {exc}')
        raise


def pause():
    (ROOT / 'STOP').write_text(json.dumps({'reason': 'RC0 operator pause',
                                           'requested_at': now()}), encoding='utf8')
    return {'stop_written': str(ROOT / 'STOP'),
            'note': 'the running worker finishes its current unit, saves and exits; '
                    'Resume continues the same campaign'}


def status():
    cfg = load_cfg()
    digest = protocol.protocol_digest(cfg)
    run = target_run(cfg)
    jobs = protocol.training_jobs(cfg)
    cells = protocol.evaluation_cells(cfg)
    trained = [job['id'] for job in jobs if training_is_complete(ROOT / job['run'],
                                                                job['final_step'])]
    done_cells = []
    for cell in cells:
        gate = ROOT / cell['run'] / 'gate.json'
        if gate.is_file():
            try:
                record = json.loads(gate.read_text(encoding='utf-8-sig'))
                if record.get('protocol_digest', '').startswith(digest[:12]):
                    done_cells.append(cell['id'])
            except (json.JSONDecodeError, OSError):
                pass
    ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
    state = safe_json(run / 'state.json') or {}
    return {'protocol': protocol.PROTOCOL, 'digest12': digest[:12],
            'run': str(run), 'frozen': (run / 'FREEZE.json').is_file(),
            'authorization_marker_present': AUTH_MARKER.is_file(),
            'campaign_state': state.get('status', 'not-started'),
            'training_complete': trained, 'training_pending': len(jobs) - len(trained),
            'cells_complete': done_cells, 'cells_pending': len(cells) - len(done_cells),
            'ledger_hours': ledger['total_hours'],
            'cap_hours': cfg['budget']['total_active_hours_cap'],
            'stop_file_present': (ROOT / 'STOP').exists()}


def prepare():
    cfg = load_cfg()
    digest = protocol.protocol_digest(cfg)
    run = target_run(cfg)
    frozen = protocol.freeze(run, cfg)
    return {'run': str(run), 'digest12': digest[:12],
            'training_jobs': len(frozen['training_jobs']),
            'evaluation_cells': frozen['evaluation_cells_count'],
            'frozen': frozen['schema'], 'execution_enabled': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--start', action='store_true')
    action.add_argument('--resume', action='store_true')
    action.add_argument('--pause', action='store_true', dest='pause')
    action.add_argument('--status', action='store_true')
    action.add_argument('--prefix-only', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker')
    args = parser.parse_args(argv)
    if args.worker:
        return run_worker(args.worker) or 0
    chosen = sum(1 for flag in ('start', 'resume', 'pause', 'status', 'prefix_only', 'prepare')
                 if getattr(args, flag))
    if chosen != 1:
        parser.error('exactly one action is required')
    if args.worker:
        return run_worker(args.worker) or 0
    if args.prepare:
        print(json.dumps(prepare(), indent=2))
    elif args.pause:
        print(json.dumps(pause(), indent=2))
    elif args.status:
        print(json.dumps(status(), indent=2))
    elif args.prefix_only:
        # prefix re-entry is resume-safe by design: completed prefix jobs are skipped
        print(json.dumps(dispatch(resume=True, prefix_only=True), indent=2))
    elif args.resume:
        print(json.dumps(dispatch(resume=True), indent=2))
    else:
        print(json.dumps(dispatch(), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
