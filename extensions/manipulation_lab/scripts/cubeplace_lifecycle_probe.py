"""Exercise the actual operator spawn with a finite CPU-only heartbeat worker."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from manipulation_lab.storage import ROOT, inside


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    run = inside(args.run)
    if not 1 <= args.steps <= 120:
        raise ValueError('CPU lifecycle probe exceeds its bounded duration')
    if ROOT / '.runtime/lifecycle_probes' not in run.parents:
        raise ValueError('Probe must remain in its isolated development directory')
    if args.worker:
        from manipulation_lab.storage import write_json
        for index in range(args.steps):
            write_json(run / 'heartbeat.json', {'pid': os.getpid(), 'step': index, 'updated_at': time.time()}, replace=True)
            time.sleep(.5)
        write_json(run / 'complete.json', {'steps': args.steps})
        return
    run.mkdir(parents=True, exist_ok=False)
    from manipulation_lab.operator import _spawn
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--run', str(run), '--steps', str(args.steps)]
    print(json.dumps(_spawn(run, env=env, command=command)))


if __name__ == '__main__':
    main()
