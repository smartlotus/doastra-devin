"""Supervise MX environment preparation only; no allocation or scientific dispatch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import bounded, environment


def sources(packet, expected_plan_sha):
    environment.verify_packet(packet, expected_plan_sha)
    plan = environment.read(Path(packet) / 'MX_ENVIRONMENT.json')
    for source in (Path(__file__), Path(bounded.__file__)):
        name = 'research/mx_kaggle_20261025/' + source.name
        if environment.sha(source) != plan['files'][name]['sha256']:
            raise ValueError('Executing preparation controller differs from frozen packet')


def worker(work):
    work = Path(work).resolve()
    cfg = environment.read(work / 'RUN_CONFIG.json')
    control = work / 'control'
    # The anchor can start before the parent finishes publishing its identity.
    deadline = time.monotonic() + 5
    while not (control / 'OWNER.json').exists() and time.monotonic() < deadline:
        time.sleep(.05)
    owner = environment.read(control / 'OWNER.json')
    if (sys.platform != 'linux' or os.getsid(0) != owner['pid']
            or bounded.identity(owner['pid']) != owner):
        raise ValueError('Environment worker must run inside its retained owned session')
    sources(cfg['packet'], cfg['expected_plan_sha'])
    def stop():
        if Path(cfg['stop']).exists():
            raise RuntimeError('STOP during environment preparation')
    def command(argv, log, env):
        # The outer retained session bounds this command AND all descendants,
        # including hashing/extraction outside the command callback.
        return subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    result = environment.restore(cfg['packet'], work, cfg['training_archive'], cfg['native_archive'],
        expected_plan_sha=cfg['expected_plan_sha'], command=command, stop=stop)
    stop()
    bounded.record(work / 'ENVIRONMENT_RESULT.json', result)


def execute(packet, expected_plan_sha, work, training_archive, native_archive, *, seconds=1800):
    packet, work = Path(packet).resolve(), Path(work).resolve()
    sources(packet, expected_plan_sha)
    environment.require_runtime()
    if work == packet or packet in work.parents or work in packet.parents:
        raise ValueError('Independent writable work directory required')
    if type(seconds) is not int or not 0 < seconds <= 1800:
        raise ValueError('Explicit environment budget of 1..1800 seconds required')
    work.mkdir(parents=True, exist_ok=False)
    config = dict(packet=str(packet), expected_plan_sha=expected_plan_sha, stop=str(work / 'STOP'),
        training_archive=str(Path(training_archive).resolve()),
        native_archive=str(Path(native_archive).resolve()), preparation_seconds=seconds)
    bounded.record(work / 'RUN_CONFIG.json', config)
    env = dict(os.environ, **environment.CHILD_ENV, PYTHONPATH=str(packet))
    result = bounded.run([sys.executable, '-B', '-m', 'research.mx_kaggle_20261025.execute',
        '--worker', str(work)], work / 'control', cwd=packet, env=env,
        seconds=seconds, grace=10, stop=work / 'STOP')
    completed = result['status'] == 'PREPARATION_EXITED' and not (work / 'STOP').exists()
    receipt = None
    if completed:
        receipt = environment.read(work / 'ENVIRONMENT_RESULT.json')
        if (receipt['status'] != 'MX_JOINT_ENVIRONMENT_RESTORED_NATIVE_PREFIX_REQUIRED'
                or receipt['contract_sha256'] != environment.CONTRACT_SHA
                or receipt['python'] != str(work / 'joint_environment/venv/bin/python')):
            raise ValueError('Actual environment result binding differs')
    final = dict(status='MX_ENVIRONMENT_PREPARED' if completed else 'MX_ENVIRONMENT_INCOMPLETE',
        preparation=result, environment=receipt, provider_release_verified=False,
        formal_execution_admitted=False, optimizer_updates=0, native_calls=0)
    bounded.record(work / 'PREPARATION_FINAL.json', final)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--packet');parser.add_argument('--plan-sha')
    parser.add_argument('--work');parser.add_argument('--training-archive');parser.add_argument('--native-archive')
    parser.add_argument('--seconds', type=int, default=1800)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker);return 0
    if not all((args.packet, args.plan_sha, args.work, args.training_archive, args.native_archive)):
        parser.error('packet, plan-sha, work, training-archive and native-archive are required')
    result = execute(args.packet, args.plan_sha, args.work, args.training_archive,
                     args.native_archive, seconds=args.seconds)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'MX_ENVIRONMENT_PREPARED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
