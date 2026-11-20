"""L1 visual-shift operator driver: detached, serial, gated dispatch of the frozen pilot.

Start/Resume/Pause/Status/Monitor map to a small detached worker that runs the already-frozen
training jobs and evaluation cells in order, honouring the project STOP marker, the shared project
lock and the GPU-idle rule. Nothing here decides the science: the protocol digest, the seed
windows and the final-checkpoint rule come from the frozen manifests.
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

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization.contracts import digest, read_json  # noqa: E402
from spatial.control import Controller, process_alive, process_identity, safe_json  # noqa: E402
from spatial.core import file_hash, inside, write_json  # noqa: E402
from spatial.runtime import Paused  # noqa: E402

CONFIG = ROOT / 'configs/generalization/l1_visual_shift_v1.json'
# DETACHED, not merely invisible: a console child dies with its window, and a launcher window the
# operator closes is the kill path that once destroyed a coordinator mid-cell.
DETACHED_FLAGS = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0
EVAL_CONDITIONS = pilot.CONDITIONS


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_cfg():
    return pilot.load_config(CONFIG)


def target_run():
    cfg = load_cfg()
    return ROOT / 'runs' / f'l1_visual_shift_{pilot.protocol_digest(cfg)[:12]}'


def related_operations(run):
    found = []
    for path in (ROOT / '.runtime/control/operations').glob('l1vs_*'):
        request = safe_json(path / 'request.json')
        if request.get('run') == str(run):
            found.append(path)
    return sorted(found, reverse=True)


def check_request(request):
    if request.get('command') != 'l1-visual-shift-pilot' or Path(request['run']) != target_run():
        raise RuntimeError('operation target is not the registered pilot path')
    if file_hash(CONFIG) != request['config_hash']:
        raise RuntimeError('configuration drift since dispatch')
    if request.get('protocol_digest') != pilot.protocol_digest(load_cfg()):
        raise RuntimeError('protocol digest drift since dispatch')


def check_gpu_idle():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10, check=True)
    for line in result.stdout.splitlines():
        if line.strip().isdigit() and int(line.strip()) != os.getpid():
            raise RuntimeError(f'GPU workers already active: {line.strip()}')


def dispatch(resume=False, prefix_only=False):
    cfg = load_cfg()
    run = target_run()
    controller = Controller(ROOT)
    with controller.dispatch_lock():
        if controller.active():
            raise RuntimeError('an existing project worker or launch request is active')
        authorization = pilot.require_launch_authorization('starting the visual-shift pilot')
        if not (run / 'FREEZE.json').is_file():
            raise RuntimeError(f'{run} is not frozen; run prepare first')
        manifest = read_json(run / 'FREEZE.json')
        if manifest['protocol_digest'] != pilot.protocol_digest(cfg):
            raise RuntimeError('the frozen manifest does not match the current protocol digest')
        if not resume and (run / 'state.json').exists():
            raise RuntimeError(f'{run} has state from an earlier run: Start will not reuse it. '
                               f'Inspect it, then use Resume (恢复L1视觉位移.bat).')
        operation = controller.operations / ('l1vs_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S')
                                            + '_' + uuid.uuid4().hex[:8])
        request = {'command': 'l1-visual-shift-pilot', 'run': str(run), 'config': str(CONFIG),
                   'config_hash': file_hash(CONFIG), 'protocol_digest': pilot.protocol_digest(cfg),
                   'resume': bool(resume), 'prefix_only': bool(prefix_only),
                   'authorization': digest(authorization), 'requested_at': now(),
                   'git_commit': _head_revision()}
        write_json(operation / 'request.json', request)
        write_json(operation / 'reservation.json', {'at': time.time(),
                                                    'owner': process_identity(os.getpid())})
        with (operation / 'supervisor.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                      '--worker', str(operation)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=DETACHED_FLAGS,
                                     close_fds=True)
        write_json(operation / 'worker_identity.json', process_identity(child.pid))
        return {'operation': str(operation), 'worker': process_identity(child.pid), 'run': str(run)}


def _head_revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return 'unknown'


def pause():
    cfg = load_cfg()
    run = target_run()
    lock = safe_json(ROOT / '.runtime/campaign.lock')
    if lock and process_alive(lock) and lock.get('run') != str(run):
        raise RuntimeError('another stage owns the project; this pause will not affect it')
    request = {'requested': now(), 'stage': 'l1-visual-shift', 'reason': 'operator pause'}
    for operation in related_operations(run):
        if process_alive(safe_json(operation / 'worker_identity.json')):
            write_json(operation / 'STOP', request, overwrite=True)
    write_json(ROOT / 'STOP', request, overwrite=True)
    return {'status': 'PAUSE_REQUESTED', 'run': str(run)}


def status():
    cfg = load_cfg()
    run = target_run()
    operations = related_operations(run)
    state = pilot.status(run, cfg)
    state['operation'] = str(operations[0]) if operations else None
    state['operation_status'] = safe_json(operations[0] / 'status.json') if operations else {}
    state['training_heartbeat'] = safe_json(run / 'heartbeat.json')
    return state


def run_worker(operation):
    operation = inside(ROOT, operation)
    request = read_json(operation / 'request.json')
    cfg = load_cfg()
    run = Path(request['run'])
    owner = process_identity(os.getpid())
    state = {'status': 'RUNNING', 'updated': now(), 'supervisor': owner, 'run': str(run),
             'prefix_only': request['prefix_only'], 'git_commit': request.get('git_commit')}
    write_json(run / 'state.json', state, overwrite=True)

    def status(phase, child=None, error=None):
        value = dict(state, status=phase, updated=now(), child=child)
        if error:
            value['error'] = error
        write_json(run / 'state.json', value, overwrite=True)
        write_json(operation / 'status.json', value, overwrite=True)

    def stopped():
        return (operation / 'STOP').exists() or (ROOT / 'STOP').exists()

    def wait_gpu_idle():
        deadline = time.monotonic() + 600
        while True:
            if stopped():
                raise Paused('operator STOP while waiting for GPU')
            try:
                check_gpu_idle()
                return
            except RuntimeError as exc:
                if 'GPU workers already active' not in str(exc) or time.monotonic() >= deadline:
                    raise
                status('WAITING_GPU', error=str(exc))
                time.sleep(5)

    def phase(name, script, arguments):
        if stopped():
            raise Paused('operator STOP; downstream stages were not started')
        check_request(request)
        if name.startswith('EVAL'):
            wait_gpu_idle()
        log = operation / f'{name}_{uuid.uuid4().hex[:8]}.log'
        with log.open('xb') as handle:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'scripts' / script),
                                      *arguments], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle,
                                     stderr=subprocess.STDOUT, creationflags=DETACHED_FLAGS)
            identity = process_identity(child.pid)
            last = 0.0
            while child.poll() is None:
                if time.monotonic() - last > 5:
                    status(name, identity)
                    last = time.monotonic()
                time.sleep(.5)
        if stopped():
            raise Paused('operator STOP acknowledged at the existing boundary')
        if child.returncode != 0:
            raise RuntimeError(f'{name} exited {child.returncode}; inspect {log}')
        return log

    try:
        status('CHECKING')
        check_request(request)
        if request['resume']:
            lock = safe_json(ROOT / '.runtime/campaign.lock')
            if lock and process_alive(lock):
                raise RuntimeError('live project lock still exists')
            if (ROOT / 'STOP').exists():
                (ROOT / 'STOP').unlink()
        if stopped():
            raise Paused('operator STOP')
        jobs = read_json(run / 'manifests' / 'TRAINING_JOBS.json')
        cells = read_json(run / 'manifests' / 'EVALUATION_CELLS.json')
        # Serial by design: one GPU worker, one training job at a time, then its five cells.
        for job in jobs:
            run_dir = ROOT / job['run']
            if (run_dir / 'terminal.json').exists():
                continue
            if stopped():
                raise Paused('operator STOP before the next training job')
            wait_gpu_idle()
            arguments = ['--arm', job['arm'], '--seed', str(job['optimizer_seed'])]
            if request['prefix_only']:
                arguments.append('--prefix-only')
            phase(f"TRAIN_{job['arm']}_{job['optimizer_seed']}", 'l1_visual_shift_train.py', arguments)
        for cell in cells:
            cell_dir = ROOT / cell['run']
            if (cell_dir / 'gate.json').exists():
                continue
            if stopped():
                raise Paused('operator STOP before the next evaluation cell')
            phase(f"EVAL_{cell['arm']}_{cell['optimizer_seed']}_{cell['condition']}",
                  'l1_visual_shift_eval.py',
                  ['--arm', cell['arm'], '--seed', str(cell['optimizer_seed']),
                   '--condition', cell['condition']])
        status('COMPLETE')
        return 0
    except Paused as exc:
        status('PAUSED', error=str(exc))
        return 3
    except Exception as exc:
        status('FAILED', error=f'{type(exc).__name__}: {exc}')
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--start', action='store_true')
    action.add_argument('--resume', action='store_true')
    action.add_argument('--pause', action='store_true')
    action.add_argument('--status', action='store_true')
    action.add_argument('--worker')
    action.add_argument('--prepare', action='store_true')
    parser.add_argument('--prefix-only', action='store_true')
    args = parser.parse_args(argv)
    if args.worker:
        return run_worker(args.worker)
    if args.prepare:
        cfg = load_cfg()
        run = target_run()
        summary = pilot.prepare(run, cfg, run / 'FREEZE.json')
    elif args.start or args.resume:
        summary = dispatch(resume=args.resume, prefix_only=args.prefix_only)
    elif args.pause:
        summary = pause()
    else:
        summary = status()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
