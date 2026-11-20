"""CLI for the 5000 revision: plan / preflight / run / worker / index.

``--updates 250`` (the default) delegates to the frozen 250 module unchanged.
``--updates 5000`` requires the three 5000 gate documents in addition to the binding.
No mode here opens a provider socket, and plan/preflight never start training.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import UPDATES_5000
from .gate import (assert_not_downgraded, load_gate, parse_schedule, resolve_profile,
                   write_json_once)


def _legacy(mode, a, profile):
    if profile.kind != 'LEGACY_250':
        raise ValueError('Not a 250 profile')
    if a.resume:
        raise ValueError('The frozen 250 line has no resume path')
    if a.checkpoint_schedule not in (None, '', '0,125,250'):
        raise ValueError('The frozen 250 checkpoint schedule is 0,125,250')
    argv = [sys.executable, '-B', '-m', 'research.pi0_modelscope_formal_20261030', mode,
            '--root', str(a.root)]
    if a.binding:
        argv += ['--binding', str(a.binding)]
    if a.contract:
        argv += ['--contract', str(a.contract)]
    if a.output:
        argv += ['--output', str(a.output)]
    return subprocess.call(argv, env=dict(os.environ))


def _plan(a):
    gate = None
    if a.updates == 5000:
        if not (a.data_binding and a.source_manifest):
            raise ValueError('A 5000 plan requires --data-binding and --source-manifest')
        gate = load_gate(a.contract, a.data_binding, a.source_manifest)
    profile = resolve_profile(a.updates, a.contract, gate=gate)
    record = plan_record(a, gate, profile)
    assert_not_downgraded(record)
    if a.output:
        write_json_once(a.output, record)
        print('wrote ' + str(Path(a.output).resolve()))
    else:
        print(json.dumps(record, indent=2))
    return 0


def plan_record(a, gate, profile):
    from .gate import plan as build_plan
    root = a.root or Path.cwd()
    return build_plan(a.updates, a.contract, data_binding_path=a.data_binding,
                      source_manifest_path=a.source_manifest,
                      schedule_text=a.checkpoint_schedule, root=root)


def _preflight(a):
    from .preflight import preflight
    if not (a.root and a.binding and a.contract and a.data_binding and a.source_manifest):
        raise ValueError('preflight requires root/binding/contract/data-binding/source-manifest')
    if not a.output:
        raise ValueError('preflight requires --output (write-once)')
    record = preflight(a.root, a.binding, a.contract, a.data_binding, a.source_manifest,
                       a.updates, a.checkpoint_schedule, a.measured, a.output,
                       costs_path=a.costs,
                       allow_unverified_budget=a.allow_unverified_budget)
    print(json.dumps(record, indent=2))
    return 0 if record['status'].startswith('AMD_5000_PREFLIGHT_GREEN') else 2


def _run(a):
    if sys.platform != 'linux':
        raise RuntimeError('Actual execution is Linux-only')
    if a.updates != UPDATES_5000:
        raise ValueError('run in this revision is for updates=5000 only')
    from . import admission_5000
    admitted = admission_5000.validate(a.root, a.binding, a.contract, a.data_binding,
                                       a.source_manifest)
    boundary = admitted['boundary']
    control = Path(a.root) / ('PI0_5000_CONTROL_' + ('resume_' if a.resume else 'fresh_')
                              + str(time.time_ns()))
    control.mkdir(exist_ok=False)
    argv = [sys.executable, '-B', '-m', 'research.pi0_modelscope_formal_20261031_5000',
            'worker', '--root', str(Path(a.root).resolve()),
            '--binding', str(Path(a.binding).resolve()),
            '--contract', str(Path(a.contract).resolve()),
            '--data-binding', str(Path(a.data_binding).resolve()),
            '--source-manifest', str(Path(a.source_manifest).resolve()),
            '--updates', '5000', '--checkpoint-schedule',
            ','.join(str(step) for step in admitted['gate'].schedule)]
    if a.resume:
        argv.append('--resume')
    if a.resume_receipt:
        argv += ['--resume-receipt', str(Path(a.resume_receipt).resolve())]
    if a.attempt_id:
        argv += ['--attempt-id', a.attempt_id]
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               PYTHONDONTWRITEBYTECODE='1')
    remaining = boundary.deadline() - time.time()
    if remaining <= 0:
        raise RuntimeError('No time left before the closeout deadline')
    timeout = False
    started = time.time()
    with (control / 'stdout.log').open('x') as out, (control / 'stderr.log').open('x') as err:
        process = subprocess.Popen(argv, env=env, stdout=out, stderr=err, start_new_session=True)
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timeout = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
    receipt = dict(returncode=process.returncode, timeout=timeout,
                   elapsed_seconds=time.time() - started, updates=5000,
                   resume=a.resume, control=str(control),
                   stdout=str(control / 'stdout.log'), stderr=str(control / 'stderr.log'),
                   actual_science='READ_ORIGINAL_PHASE_PROVIDER_PROOFS',
                   release='NOT_PERFORMED')
    with (control / 'RESULT.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2))
    return 1 if timeout or process.returncode else 0


def _worker(a):
    if sys.platform != 'linux':
        raise RuntimeError('Actual execution is Linux-only')
    if a.updates != UPDATES_5000:
        raise ValueError('worker in this revision is for updates=5000 only')
    for name in ('root', 'binding', 'contract', 'data_binding', 'source_manifest'):
        if getattr(a, name) is None:
            raise ValueError('worker requires --' + name.replace('_', '-'))
    gate = load_gate(a.contract, a.data_binding, a.source_manifest)
    profile = resolve_profile(a.updates, a.contract, gate=gate)
    schedule = parse_schedule(a.checkpoint_schedule, profile)
    from .adapter_5000 import execute
    value = execute(a.root, a.binding.resolve(), a.contract.resolve(),
                    a.data_binding.resolve(), a.source_manifest.resolve(),
                    updates=a.updates, schedule=schedule, resume=a.resume,
                    resume_receipt=a.resume_receipt, attempt_id=a.attempt_id)
    print(json.dumps(value, indent=2))
    return 0


def _index(a):
    from .reporting import write_all
    if not a.root:
        raise ValueError('index requires --root')
    gate = None
    profile = None
    if a.updates == 5000:
        if not (a.contract and a.data_binding and a.source_manifest):
            raise ValueError('A 5000 index requires contract/data-binding/source-manifest')
        gate = load_gate(a.contract, a.data_binding, a.source_manifest)
        profile = resolve_profile(5000, a.contract, gate=gate)
    elif a.updates == 250:
        profile = resolve_profile(250, a.contract)
    else:
        raise ValueError('Unregistered update budget ' + str(a.updates))
    schedule = profile.schedule
    if a.checkpoint_schedule:
        schedule = tuple(int(piece) for piece in a.checkpoint_schedule.split(','))
    runroot = Path(a.root) / 'science_run'
    result = write_all(runroot, schedule, gate=gate)
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'preflight', 'run', 'worker', 'index'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--binding', type=Path)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--data-binding', type=Path)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--updates', type=int, default=250)
    parser.add_argument('--checkpoint-schedule')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-receipt', type=Path)
    parser.add_argument('--attempt-id')
    parser.add_argument('--measured', type=Path)
    parser.add_argument('--costs', type=Path)
    parser.add_argument('--allow-unverified-budget', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'plan':
        return _plan(args)
    if args.mode == 'index':
        return _index(args)
    if args.updates == 250:
        profile = resolve_profile(250, args.contract, gate=None)
        return _legacy(args.mode, args, profile)
    if args.updates != 5000:
        raise ValueError('Unregistered update budget ' + str(args.updates))
    if args.mode == 'preflight':
        return _preflight(args)
    if args.mode == 'run':
        return _run(args)
    if args.mode == 'worker':
        return _worker(args)
    if args.mode == 'index':
        return _index(args)
    raise AssertionError(args.mode)


if __name__ == '__main__':
    sys.exit(main())
