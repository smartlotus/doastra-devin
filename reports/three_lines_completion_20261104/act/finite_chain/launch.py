"""Detach the single, bounded ACT controller from this terminal."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from common import HERE, ROOT, acceptance_path, lock, observer, put, require_running_allowed


def launch(start, max_batches, wall_seconds, adopt_034):
    import psutil

    assert 35 <= start < 380 and 1 <= max_batches <= 351 and 0 < wall_seconds <= 172800
    require_running_allowed(start)
    if not acceptance_path(start - 1).is_file():
        assert start == 35 and adopt_034 and (observer(34) / 'LAUNCH.json').is_file()
    logs = ROOT / '.runtime' / 'act_finite_chain'
    logs.mkdir(parents=True, exist_ok=True)
    with lock(logs / '.launch.lock'):
        # The controller acquires this same OS-owned lock before any Save.
        with lock(HERE / '.act_chain.lock'):
            pass
        attempt = logs / str(time.time_ns())
        attempt.mkdir()
        command = [sys.executable, '-B', str(HERE / 'controller.py'), '--start', str(start),
                   '--max-batches', str(max_batches), '--wall-seconds', str(wall_seconds)]
        if adopt_034:
            command.append('--adopt-034')
        put(attempt / 'INTENT.json', dict(command=command, scientific_scope='exact remaining ACT units',
                                         provider_mutations=0, observed_epoch=time.time()))
        with (attempt / 'events.jsonl').open('xb') as out, (attempt / 'stderr.private').open('xb') as err:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                close_fds=True, creationflags=subprocess.DETACHED_PROCESS |
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB)
        process = psutil.Process(child.pid)
        receipt = dict(pid=child.pid, create_time=process.create_time(), log=str(attempt / 'events.jsonl'),
                       command=command, observed_epoch=time.time())
        put(attempt / 'LAUNCH.json', receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--max-batches', type=int, required=True)
    parser.add_argument('--wall-seconds', type=int, required=True)
    parser.add_argument('--adopt-034', action='store_true')
    args = parser.parse_args()
    launch(args.start, args.max_batches, args.wall_seconds, args.adopt_034)
