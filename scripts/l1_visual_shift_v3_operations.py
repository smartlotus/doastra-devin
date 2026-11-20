"""Corrected v3 operator driver: detached, serial, and gated on evidence rather than filenames.

Differences from the v1 driver, all of them responses to stage 01 assertion G:

* dispatch requires an authorization record that names the action, the v3 protocol digest, the run
  and the hour cap — not merely a file whose two booleans are true;
* the campaign cap is read from **one global ledger** over every training job and every cell, and is
  checked before each phase, instead of comparing the cap against one cell's own elapsed time;
* completed work is skipped only when `gate_is_complete` proves the gate (verdict, expected count,
  jobs hash, evidence records, completeness screen); a FAILED, partial, corrupt or unaccounted cell
  re-runs;
* GPU ownership comes from the compute-app table and **fails closed** on unparseable output; a
  CPU-only Python process, belonging to anyone, is never a blocker and is never killed.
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
from research.generalization import visual_shift_v3 as v3  # noqa: E402
from spatial.control import Controller, process_alive, process_identity, safe_json  # noqa: E402
from spatial.core import file_hash, inside, write_json  # noqa: E402
from spatial.runtime import Paused  # noqa: E402

CONFIG = ROOT / 'configs/generalization/l1_visual_shift_v3.json'
AUTH_MARKER = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'
DETACHED_FLAGS = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) \
    if os.name == 'nt' else 0


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_cfg():
    return v3.load_config(CONFIG)


def target_run(cfg=None):
    cfg = load_cfg() if cfg is None else cfg
    return ROOT / 'runs' / f'l1_visual_shift_{v3.protocol_digest(cfg)[:12]}'


def check_request(request):
    cfg = load_cfg()
    if request.get('command') != 'l1-visual-shift-v3':
        raise RuntimeError('not a v3 control request')
    if Path(request['run']) != target_run(cfg):
        raise RuntimeError('operation target is not the registered v3 path')
    if file_hash(CONFIG) != request['config_hash']:
        raise RuntimeError('configuration drift since dispatch')
    digest = v3.protocol_digest(cfg)
    if request.get('protocol_digest') != digest:
        raise RuntimeError('protocol digest drift since dispatch')
    execution_control.require_authorized(AUTH_MARKER, request['action'], digest,
                                        cfg['budget']['total_active_hours_cap'],
                                        run_root=request['run'])


def training_is_complete(job_run, expected_updates=5000):
    """A terminal file alone is not proof; the checkpoint must exist and match the recorded step."""
    from spatial.student_train import verify_checkpoint
    terminal = safe_json(job_run / 'terminal.json')
    if not terminal:
        return False, 'no terminal.json'
    reasons = []
    if terminal.get('status') != 'COMPLETE':
        reasons.append(f"status {terminal.get('status')!r}")
    if int(terminal.get('updates', -1)) != expected_updates:
        reasons.append(f"updates {terminal.get('updates')} != {expected_updates}")
    checkpoint = terminal.get('last_checkpoint') or terminal.get('checkpoint')
    if not checkpoint:
        reasons.append('no checkpoint recorded')
        return False, reasons
    try:
        receipt = verify_checkpoint(Path(checkpoint))
    except Exception as exc:
        reasons.append(f'checkpoint verification failed: {exc}')
        return False, reasons
    if int(receipt['step']) != expected_updates:
        reasons.append(f"checkpoint step {receipt['step']} != {expected_updates}")
    if terminal.get('contract_version') != 'student-contract-v3':
        reasons.append('terminal receipt is not from the corrected contract')
    return not reasons, reasons


def dispatch(resume=False, prefix_only=False):
    cfg = load_cfg()
    digest = v3.protocol_digest(cfg)
    run = target_run(cfg)
    action = 'timing_prefix' if prefix_only else 'full_pilot'
    controller = Controller(ROOT)
    with controller.dispatch_lock():
        if controller.active():
            raise RuntimeError('an existing project worker or launch request is active')
        authorization = execution_control.require_authorized(
            AUTH_MARKER, action, digest, cfg['budget']['total_active_hours_cap'], run_root=str(run))
        if not (run / 'FREEZE.json').is_file():
            raise RuntimeError(f'{run} is not frozen; run --prepare first')
        frozen = safe_json(run / 'FREEZE.json')
        if frozen.get('protocol_digest') != digest:
            raise RuntimeError('the frozen manifest does not match the current v3 digest')
        ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
        headroom = execution_control.assert_within_cap(
            ledger, cfg['budget']['total_active_hours_cap'],
            stage='resume' if resume else 'start')
        if not resume and (run / 'state.json').exists():
            raise RuntimeError(f'{run} already has state from an earlier attempt; inspect it and '
                               f'use Resume, which will not reuse a stale status file')
        operation = controller.operations / ('l1vs3_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S')
                                            + '_' + uuid.uuid4().hex[:8])
        request = {'command': 'l1-visual-shift-v3', 'action': action, 'run': str(run),
                   'config': str(CONFIG), 'config_hash': file_hash(CONFIG),
                   'protocol_digest': digest, 'resume': bool(resume),
                   'prefix_only': bool(prefix_only), 'authorization': authorization,
                   'ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                          'entities': ledger['entities_counted']},
                   'headroom_hours': headroom['remaining_hours'], 'requested_at': now(),
                   'git_commit': _head_revision()}
        write_json(operation / 'request.json', request)
        write_json(operation / 'reservation.json', {'at': time.time(),
                                                   'owner': process_identity(os.getpid())})
        with (operation / 'supervisor.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                      '--worker', str(operation)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=DETACHED_FLAGS, close_fds=True)
        write_json(operation / 'worker_identity.json', process_identity(child.pid))
        return {'operation': str(operation), 'worker': process_identity(child.pid),
                'run': str(run), 'action': action, 'headroom_hours': headroom['remaining_hours']}


def _head_revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return 'unknown'


def pause():
    run = target_run()
    lock = safe_json(ROOT / '.runtime/campaign.lock')
    if lock and process_alive(lock) and lock.get('run') != str(run):
        raise RuntimeError('another stage owns the project; this pause will not affect it')
    request = {'requested': now(), 'stage': 'l1-visual-shift-v3', 'reason': 'operator pause'}
    controller = Controller(ROOT)
    for path in sorted(controller.operations.glob('l1vs3_*'), reverse=True):
        if run == target_run() and safe_json(path / 'request.json').get('run') == str(run):
            if process_alive(safe_json(path / 'worker_identity.json')):
                write_json(path / 'STOP', request, overwrite=True)
    write_json(ROOT / 'STOP', request, overwrite=True)
    return {'status': 'PAUSE_REQUESTED', 'run': str(run)}


def status():
    cfg = load_cfg()
    run = target_run(cfg)
    ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
    cells = v3.evaluation_cells(cfg)
    complete_cells = 0
    blocked = {}
    for cell in cells:
        directory = ROOT / cell['run']
        skip, reasons = execution_control.gate_is_complete(
            directory, cell, _jobs_hash(directory),
            cfg['evaluation']['minimum_valid_per_cell'])
        if skip:
            complete_cells += 1
        elif reasons:
            blocked[cell['id']] = reasons
    jobs = v3.training_jobs(cfg)
    trained = 0
    for job in jobs:
        ok, _reasons = training_is_complete(ROOT / job['run'], job['updates'])
        trained += int(ok)
    ownership = execution_control.gpu_ownership()
    return {'schema': 'l1-visual-shift-v3-status-v1', 'run': str(run),
            'protocol_digest': v3.protocol_digest(cfg), 'digest12': v3.protocol_digest(cfg)[:12],
            'training_complete': trained, 'models_expected': len(jobs),
            'cells_complete': complete_cells, 'cells_expected': len(cells),
            'cells_blocked': blocked, 'ledger': ledger,
            'gpu_ownership': ownership, 'execution_enabled': False,
            'authorization_marker_present': AUTH_MARKER.is_file()}


def _jobs_hash(directory):
    path = Path(directory) / 'jobs.json'
    if not path.is_file():
        return None
    from spatial.core import digest
    return digest(json.loads(path.read_text(encoding='utf-8-sig')))


def run_worker(operation):
    operation = inside(ROOT, operation)
    request = safe_json(operation / 'request.json')
    if not request.get('run'):
        raise RuntimeError('a v3 worker requires a request.json with an explicit run')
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
            emit('WAITING_GPU', error=f'{verdict["state"]}: {verdict.get("foreign_pids") or verdict.get("reason")}')
            time.sleep(5)

    def phase(name, script, arguments):
        if stopped():
            raise Paused('operator STOP; downstream phases were not started')
        check_request(request)
        ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
        execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                           stage=name)
        if name.startswith('EVAL'):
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
        jobs = v3.training_jobs(cfg)
        cells = v3.evaluation_cells(cfg)
        minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
        for job in jobs:
            job_run = ROOT / job['run']
            complete, _reasons = training_is_complete(job_run, job['updates'])
            if complete and not request['prefix_only']:
                continue
            if stopped():
                raise Paused('operator STOP before the next training job')
            wait_for_idle_gpu()
            arguments = ['--arm', job['arm'], '--seed', str(job['optimizer_seed'])]
            if request['prefix_only']:
                arguments.append('--prefix-only')
            phase(f"TRAIN_{job['arm']}_{job['optimizer_seed']}",
                  'l1_visual_shift_v3_train.py', arguments)
        for cell in cells:
            directory = ROOT / cell['run']
            skip, _reasons = execution_control.gate_is_complete(directory, cell,
                                                                _jobs_hash(directory), minimum_valid)
            if skip:
                continue
            if stopped():
                raise Paused('operator STOP before the next evaluation cell')
            phase(f"EVAL_{cell['arm']}_{cell['optimizer_seed']}_{cell['condition']}",
                  'l1_visual_shift_v3_eval.py',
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


def prepare():
    cfg = load_cfg()
    digest = v3.protocol_digest(cfg)
    run = target_run(cfg)
    frozen, jobs, cells = v3.freeze(run, cfg, ROOT / cfg['data']['bundle'])
    return {'run': str(run), 'digest12': digest[:12], 'training_jobs': len(jobs),
            'evaluation_cells': len(cells), 'frozen': frozen['schema'],
            'execution_enabled': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--start', action='store_true')
    action.add_argument('--resume', action='store_true')
    action.add_argument('--pause', action='store_true')
    action.add_argument('--status', action='store_true')
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--worker')
    parser.add_argument('--prefix-only', action='store_true')
    args = parser.parse_args(argv)
    if args.worker:
        return run_worker(args.worker)
    summary = (prepare() if args.prepare else
               dispatch(resume=args.resume, prefix_only=args.prefix_only)
               if (args.start or args.resume) else
               pause() if args.pause else status())
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
