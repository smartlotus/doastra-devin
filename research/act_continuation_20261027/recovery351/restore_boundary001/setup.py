"""Bounded Linux CPU control-chain fixture; never production restoration/admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

PROJECT = Path(__file__).resolve().parents[4]
REPORT = PROJECT / 'reports/act_continuation_20261027/recovery351/restore_boundary001'
PACKAGE = 'research.act_continuation_20261027.recovery351.restore_boundary001'


def save(path, value):
    with path.open('x', encoding='utf8') as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write('\n')


def event(root, name, **extra):
    save(root / (name + '.json'), dict(pid=os.getpid(), ppid=os.getppid(),
         boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
         monotonic=time.monotonic(), executable=sys.executable, **extra))


def command(mode, root):
    return [sys.executable, '-B', '-m', PACKAGE + '.setup', mode, '--root', str(root)]


def prepare(root, kind):
    root.mkdir()
    # Shape-only fixture. No real assignment, source closure, models or credentials.
    save(root / 'FIXTURE_ONLY.json', dict(kind=kind, production_admission=False,
         restoration='integer CPU sentinel only', provider_calls=0, model_calls=0))
    budgets = dict(setup_seconds=1800, worker_seconds=36000,
        closeout_reserve_seconds=1800, stop_grace_seconds=180, provider_seconds=37810,
        controls=351000, physics_steps=17550000, neural_queries=58617,
        new_qualification_queries=4, native_fixture_seconds=180,
        qualification_controls=49, qualification_physics=2450, qualification_renders=6)
    save(root / 'DEPLOYMENT003.json', dict(task_id='ACT-RECOVERY351-20261027',
        assignments=1, replacements=0, budgets=budgets, source=[], fixture_only=True))
    save(root / 'DEPLOYMENT_STARTED.json', dict(started_wall=time.time()))
    context = dict(task_id='ACT-RECOVERY351-20261027', endpoint='LOCAL_CPU_FIXTURE_NO_PROVIDER',
        notebook_uuid='00000000-0000-4000-8000-000000000001', source_packet_sha256='0' * 64)
    save(root / 'ASSIGNMENT.json', dict(context,
        status='ROOT_VERIFIED_ACT_RECOVERY351_ACTUAL_ASSIGNMENT', resource_admitted=True,
        replacement=False, provider_observation_sha256='0' * 64,
        fixture_only=True, not_an_admission_receipt=True))
    save(root / 'JOB_CONFIG.json', context)
    save(root / 'PACKET_ORIGIN.json', dict(sha256='0' * 64, fixture_only=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['test', 'outer', 'run', 'restore', 'bind-and-run'])
    p.add_argument('--root', type=Path, default=REPORT)
    a = p.parse_args()
    root = a.root.resolve()
    root.relative_to(REPORT)
    assert sys.platform == 'linux'
    # Do not permit this test to create sockets, even accidentally in an import.
    def offline(event_name, args):
        if event_name.startswith('socket.'):
            raise RuntimeError('Network forbidden in CPU boundary fixture')
    sys.addaudithook(offline)
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001 import owned
    if a.mode == 'restore':
        event(root, 'RESTORE_CHILD', cpu_sum=sum(range(10000)))
        save(root / 'RECOVERY351_SETUP.json', dict(python=sys.executable,
             fixture_only=True, model_constructions=0, native_calls=0))
    elif a.mode == 'run':
        event(root, 'BEFORE_SETUP_RUN')
        from research.act_continuation_20261027.recovery351.deployment003 import setup
        # Execute the unchanged production run code object. Only its child module
        # namespace changes, to substitute CPU restore and stop before worker/GPU.
        namespace = dict(setup.run.__globals__, __package__=PACKAGE)
        types.FunctionType(setup.run.__code__, namespace)(root)
    elif a.mode == 'bind-and-run':
        before = json.loads((root / 'BEFORE_SETUP_RUN.json').read_text())
        event(root, 'AFTER_EXECV', same_pid=before['pid'] == os.getpid())
        assert before['pid'] == os.getpid(), 'exec must retain PID'
        kind = json.loads((root / 'FIXTURE_ONLY.json').read_text())['kind']
        if kind == 'original_bind':
            from research.act_continuation_20261027.recovery351.deployment003.binding import bind
            bind(root)  # Unmodified; expected missing NumPy is retained verbatim.
        event(root, 'TERMINAL_SENTINEL', kind=kind, model_calls=0, native_calls=0)
    elif a.mode == 'outer':
        event(root, 'OUTER_SUPERVISOR')
        owned.supervise(command('run', root), root / 'STOP', 12, grace=2, cwd=PROJECT)
        assert not owned.descendants()
        event(root, 'OUTER_COMPLETE')
    else:
        # The production relay passes cold as PYTHONPATH to setup.run, whose
        # restore child changes cwd. Use this checkout as the fixture equivalent.
        os.environ['PYTHONPATH'] = str(PROJECT)
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        root.mkdir(parents=True, exist_ok=True)
        results = []
        for kind in ('exec_sentinel', 'original_bind'):
            target = root / kind
            prepare(target, kind)
            error = None
            start = time.monotonic()
            with (target / 'CHAIN.log').open('xb') as log:
                try:
                    owned.supervise(command('outer', target), target / 'STOP', 20,
                        grace=3, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                except Exception as exc:
                    error = repr(exc)
            descendants = owned.descendants()
            row = dict(case=kind, seconds=time.monotonic()-start, error=error,
                restore_child=(target/'RESTORE_CHILD.json').exists(),
                exec_reached=(target/'AFTER_EXECV.json').exists(),
                terminal_sentinel=(target/'TERMINAL_SENTINEL.json').exists(),
                descendants_after=descendants)
            results.append(row)
            assert not descendants, 'Owned child remains; stop testing'
        assert results[0]['terminal_sentinel'] and results[0]['error'] is None
        assert results[1]['restore_child'] and results[1]['exec_reached']
        production = PROJECT/'research/act_continuation_20261027/recovery351/deployment003/setup.py'
        result = dict(status='REAL_CONTROL_CHAIN_PASS_BIND_NOT_ACCEPTED', cases=results,
            production_setup_sha256=hashlib.sha256(production.read_bytes()).hexdigest(),
            interpreter=sys.executable, limits=['CPU restore fixture, not environment/model restoration',
            'Unmodified setup.run with child module namespace redirected to fixture',
            'No true assignment or inherited evidence; no production binding acceptance',
            'No native worker, model, network, credentials, cloud or scientific call'])
        save(root/'RESULT.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
