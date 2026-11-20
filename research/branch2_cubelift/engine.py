"""B2 engine reuses the existing policy evaluator and its atomic episode commits."""
import json
import math
import os
import subprocess
import sys
import time

from .common import ROOT, LAB, RUN, OP, read, write, contract, stopped, alive


def reserve(category, *, controls=0, physics=0, renders=0, resets=0):
    c = contract_cached()
    path = RUN / 'BUDGET.json'
    b = read(path) if path.exists() else {}
    entries = b.setdefault('reserved_upper_bounds', {})
    counts = entries.setdefault(category, dict(controls=0, physics=0, renders=0, resets=0))
    requested = dict(controls=controls, physics=physics, renders=renders, resets=resets)
    for key, value in requested.items():
        if counts[key] + value > c['caps'][category][key]:
            raise RuntimeError('B2 cumulative finite budget exhausted: ' + category + '/' + key)
    for key, value in requested.items(): counts[key] += value
    b['updated_at'] = time.time()
    b['accounting'] = 'Reserved before native calls; a killed/failed call retains its upper bound, never refunded or reported as exact actual work.'
    write(path, b, replace=True)


_contract = None


def contract_cached():
    global _contract
    if _contract is None: _contract = contract()
    return _contract


def begin_unit_attempt(index, cap):
    ledger = read(RUN / 'UNIT_WALL.json') if (RUN / 'UNIT_WALL.json').exists() else {}
    entry = ledger.setdefault(str(index), {'spent_seconds': 0.})
    if entry.get('open_attempt') is not None:
        raise RuntimeError('Unit wall attempt unresolved; no replay or time reset')
    if entry['spent_seconds'] >= cap:
        raise RuntimeError('Unit cumulative wall cap exhausted')
    entry['open_attempt'] = {'reserved_at': time.time(), 'remaining_seconds': cap - entry['spent_seconds']}
    write(RUN / 'UNIT_WALL.json', ledger, replace=True)
    return time.monotonic(), entry['spent_seconds']


def wait_unit(child, index, *, started, previous, unit_cap, global_remaining, child_identity):
    unit_remaining = unit_cap - previous - (time.monotonic() - started)
    allowance = min(global_remaining, unit_remaining)
    expired = False
    try:
        try:
            if allowance <= 0: raise subprocess.TimeoutExpired(str(child_identity), 0)
            code = child.wait(timeout=allowance)
        except subprocess.TimeoutExpired:
            expired = True
            child.kill()  # Only this exact Popen child, never a process keyword scan.
            code = child.wait()
            write(RUN / 'HARD_DEADLINE.json', {'unit': index, 'child': child_identity, 'exit_code': code,
                  'unit_previous_seconds': previous, 'unit_cap_seconds': unit_cap, 'wait_allowance_seconds': allowance})
        return code, expired
    finally:
        ledger = read(RUN / 'UNIT_WALL.json')
        ledger[str(index)] = {'spent_seconds': previous + time.monotonic() - started, 'open_attempt': None,
                              'last_exit': 'HARD_DEADLINE' if expired else 'CHILD_EXIT'}
        write(RUN / 'UNIT_WALL.json', ledger, replace=True)


def execute_registered_units(owner):
    c = contract_cached()
    units = c['units']
    started = time.monotonic()
    used = read(RUN / 'BUDGET.json').get('active_wall_seconds', 0) if (RUN / 'BUDGET.json').exists() else 0
    for index, unit in enumerate(units):
        if stopped(): return False
        lab_run = LAB / unit['run']
        if (lab_run / 'EVALUATION_REPORT.json').exists():
            sys.path.insert(0, str(LAB / 'src')) if str(LAB / 'src') not in sys.path else None
            from manipulation_lab.evaluation import eval_report
            old = eval_report(lab_run)
            prior_manifest = read(lab_run / 'manifest.json')
            prior = prior_manifest['identity']
            assert prior['checkpoint_sha256'] == unit['checkpoint_sha256']
            assert prior['b2_endpoint']['contract_digest'] == c['digest']
            assert prior_manifest['seeds'] == [unit['root']] and prior['spec']['task'] == 'cube_lift'
            if old['complete']:
                assert old['completed'] == 1
                continue
        remaining = c['formal_wall_seconds'] - used - (time.monotonic() - started)
        if remaining <= 1: return False
        log_path = OP / ('unit_' + str(index) + '_' + str(time.time_ns()) + '.log')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write(RUN / 'STATUS.json', {'status': 'RUNNING', 'stage': 'B2-2', 'unit': index, 'total': len(units),
                                    'root': unit['root'], 'model_seed': unit['model_seed'], 'child_progress': str(lab_run / 'progress.json'),
                                    'updated_at': time.time()}, replace=True)
        unit_started, unit_previous = begin_unit_attempt(index, c['per_unit_wall_seconds'])
        with log_path.open('xb') as f:
            child = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'research.branch2_cubelift.engine', str(index)],
                                     cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            import psutil
            child_owner = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time(), 'unit': index,
                           'run': str(RUN), 'contract_digest': c['digest'], 'log': str(log_path)}
            write(RUN / 'CHILD.json', child_owner, replace=True)
            code, expired = wait_unit(child, index, started=unit_started, previous=unit_previous,
                                      unit_cap=c['per_unit_wall_seconds'],
                                      global_remaining=c['formal_wall_seconds'] - used - (time.monotonic() - started),
                                      child_identity=child_owner)
            if expired: return False
        if code:
            raise RuntimeError('B2 unit child failed; no automatic replay: ' + str(log_path))
        result = read(lab_run / 'EVALUATION_REPORT.json')
        if not result['complete']: return False
    return True


def unit_child(index):
    c = contract_cached()
    owner = read(RUN / 'owner.json')
    if owner['contract_digest'] != c['digest'] or not alive(owner):
        raise RuntimeError('B2 parent identity missing')
    sys.path.insert(0, str(LAB / 'src'))
    from manipulation_lab import evaluation as base, env as env_module
    from .endpoint import build_evaluator, binding
    from .control import admission
    unit = c['units'][index]
    lab_run = LAB / unit['run']
    previous_controls = 0
    partial = lab_run / 'budget_partial_000.npz'
    if partial.exists():
        import numpy as np
        with np.load(partial, allow_pickle=False) as blob: previous_controls = len(blob['action'])
    old_env = env_module.CubeEnv
    reset_category = 'reentry' if lab_run.exists() else 'science'

    class MeteredEnv(old_env):
        def reset(self, *args, **kwargs):
            reserve(reset_category, physics=250, renders=2, resets=1)
            return super().reset(*args, **kwargs)

        def step(self, action):
            category = 'reentry' if self.step_count < previous_controls else 'science'
            reserve(category, controls=1, physics=50, renders=2)
            return super().step(action)

    env_module.CubeEnv = MeteredEnv  # Local child process only; no source/module state shared with other workers.

    def preflight(**_):
        return admission(owner)

    def should_stop(*_, **__):
        return stopped() or not alive(owner) or read(ROOT / '.runtime/campaign.lock') != owner

    evaluator = build_evaluator(base, binding={**binding(), 'contract_digest': c['digest']},
                                preflight=preflight, should_stop=should_stop)
    result = evaluator(lab_run, LAB / unit['checkpoint'], [unit['root']], execution_steps=4,
                       purpose='research', max_seconds=c['per_unit_wall_seconds'],
                       disk_floor_bytes=c['disk_floor_bytes'], resume=lab_run.exists(),
                       initial_recipes=[unit['recipe']], placement_feedback=None)
    print(json.dumps({'unit': index, 'result': result}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    unit_child(int(sys.argv[1]))
