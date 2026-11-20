"""Human controls and detached execution for the finite remaining ACT queue."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from common import ACT, HERE, ROOT, lock, prepared, put, read, require_running_allowed
from autonomy import MAX_WALL_SECONDS, latest, run

LOGS = ROOT / '.runtime/act_auto_queue'
STOP = HERE / 'STOP'
OPERATOR = 'ACT_AUTO_QUEUE_OPERATOR_20261107'


def active_launch():
    if not LOGS.is_dir():
        return None
    for path in sorted(LOGS.glob('*/LAUNCH.json'), reverse=True):
        value = read(path)
        try:
            process = psutil.Process(value['pid'])
            if abs(process.create_time() - value['create_time']) < .01:
                assert process.cmdline() == value['command'], 'Live PID has unexpected command'
                return value
        except psutil.NoSuchProcess:
            pass
    return None


def status():
    last, accepted = latest()
    launch = active_launch()
    newest = sorted(LOGS.glob('*/LAUNCH.json'), reverse=True) if LOGS.exists() else []
    receipt = launch or (read(newest[0]) if newest else None)
    event = None
    if receipt:
        with Path(receipt['log']).open('r', encoding='utf8', errors='replace') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    pass
    stops = []
    try:
        require_running_allowed(last + 1)
    except RuntimeError as exc:
        stops.append(str(exc))
    return dict(last_accepted=last, partition=accepted['formal_partition_after'],
                queue_owner=launch, last_event=event, stop_requests=stops,
                state=('PAUSE_REQUESTED' if launch and stops else
                       'RUNNING' if launch else 'PAUSED' if stops else
                       'COMPLETE' if (ACT / 'final_results/ACT_SUMMARY.json').is_file() else
                       'RESULTS_PENDING' if accepted['formal_partition_after']['known_unexecuted'] == 0 else 'STOPPED'),
                observed_epoch=time.time(), logs=str(LOGS))


def pause():
    with lock(LOGS / '.launch.lock'):
        if STOP.exists():
            print(json.dumps(dict(status='EXISTING_STOP_PRESERVED', path=str(STOP))))
            return
        put(STOP, dict(owner=OPERATOR, requested_epoch=time.time(),
                       boundary='Finish current submitted batch collection, block the next Save'))
    print(json.dumps(dict(status='PAUSE_REQUESTED', path=str(STOP),
                          boundary='Current batch, at most its frozen 7200-second provider lease plus collection')))


def launch(resume=False, wall_seconds=MAX_WALL_SECONDS):
    assert 0 < wall_seconds <= MAX_WALL_SECONDS
    LOGS.mkdir(parents=True, exist_ok=True)
    with lock(LOGS / '.launch.lock'):
        active = active_launch()
        if active:
            print(json.dumps(dict(status='ALREADY_RUNNING', **active)))
            return
        # The old controller and this program hold the same OS-owned writer lock.
        with lock(HERE / '.act_chain.lock'):
            pass
        last, prior = latest()
        next_freeze = prepared(last + 1) / 'FREEZE.json'
        if next_freeze.is_file() and read(next_freeze).get('drive_export_mode') == 'separate_cloud_publisher':
            raise RuntimeError('Next ACT batch uses separate cloud publication. Use its pinned preflight and provider entry.')
        if last >= 54 and prior['formal_partition_after']['known_unexecuted'] and not (HERE / 'CLOUD_FIRST').is_file():
            raise RuntimeError('Remaining ACT batches require the verified cloud-first route')
        if resume and STOP.exists():
            marker = read(STOP)
            assert marker.get('owner') == OPERATOR, 'This STOP belongs to another controller or user'
            put(LOGS / f'RESUME_{time.time_ns()}.json', dict(stop=marker, last_accepted=last))
            STOP.unlink()
        require_running_allowed(last + 1)
        attempt = LOGS / str(time.time_ns())
        attempt.mkdir()
        command = [sys.executable, '-B', str(HERE / 'program.py'), '_run', '--wall-seconds', str(wall_seconds)]
        put(attempt / 'INTENT.json', dict(command=command, last_accepted=last,
            partition=prior['formal_partition_after'], scientific_scope='Original remaining ACT prefix',
            host_wall_seconds=wall_seconds, observed_epoch=time.time()))
        with (attempt / 'events.jsonl').open('xb') as out, (attempt / 'stderr.private').open('xb') as err:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, close_fds=True,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP |
                              subprocess.CREATE_BREAKAWAY_FROM_JOB)
        process = psutil.Process(child.pid)
        receipt = dict(pid=child.pid, create_time=process.create_time(), command=command,
                       log=str(attempt / 'events.jsonl'), observed_epoch=time.time())
        put(attempt / 'LAUNCH.json', receipt)
        print(json.dumps(dict(status='QUEUE_LAUNCHED', **receipt)), flush=True)


def monitor():
    import msvcrt
    while True:
        print('\033[2J\033[HACT automatic queue. Q closes this read-only view.', flush=True)
        print(json.dumps(status(), indent=2), flush=True)
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ('\x00', '\xe0'):
                    msvcrt.getwch()
                elif key.lower() == 'q':
                    return
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('start', 'resume', 'pause', 'status', 'monitor', '_run'))
    parser.add_argument('--wall-seconds', type=int, default=MAX_WALL_SECONDS)
    args = parser.parse_args()
    if args.operation == '_run':
        try:
            run(args.wall_seconds)
        except Exception as exc:
            import controller
            controller.emit('QUEUE_STOPPED', error_type=type(exc).__name__, reason=str(exc))
            raise
    elif args.operation in ('start', 'resume'):
        launch(args.operation == 'resume', args.wall_seconds)
    elif args.operation == 'status':
        print(json.dumps(status(), indent=2))
    elif args.operation == 'pause':
        LOGS.mkdir(parents=True, exist_ok=True)
        pause()
    else:
        monitor()


if __name__ == '__main__':
    main()
