import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from manipulation_lab import horizon_runtime as h, horizon_results, operator, storage, telemetry, runtime


@pytest.fixture
def operation(tmp_path, monkeypatch):
    for m in (h, storage, telemetry, operator):
        monkeypatch.setattr(m, 'inside', lambda p: Path(p))
    monkeypatch.setattr(h, 'ROOT', tmp_path)
    monkeypatch.setattr(h, 'PROJECT', tmp_path)
    monkeypatch.setattr(h, 'resource_policy', lambda p: {})
    op = tmp_path / 'operation'
    op.mkdir()
    active = tmp_path / 'active.json'
    monkeypatch.setattr(operator, 'ACTIVE', active)
    return op, active


def test_frozen_plan_four_models_and_reserved_windows_remain_separate():
    p = h.load_plan(verify_models=True)
    assert sum(x['active_cap_seconds'] for x in p['units']) == 4980
    old = storage.read_json(storage.ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')['payload']
    assert not {r['seed'] for r in p['initial_states']} & {r['seed'] for name in ('CP3', 'CP4') for r in old[name]}
    assert h.resource_policy(p)['required_free_mib'] > 512


def test_dispatch_pause_skip_and_complete_uses_one_bounded_pipeline(operation, monkeypatch):
    op, active = operation
    units = [{'id': f'u{i}', 'run': f'run{i}', 'active_cap_seconds': 10, 'kind': 'evaluation'} for i in range(3)]
    plan = {'active_cap_seconds': 5400, 'units': units}
    monkeypatch.setattr(h, 'verify_request', lambda _: {'plan': plan})
    monkeypatch.setattr(h, 'should_stop', lambda _: False)
    monkeypatch.setattr(h, 'disk_admission', lambda _: 1000)
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 12.})
    calls, verified = [], []
    def execute(unit, _):
        calls.append(unit['id'])
        telemetry.progress(h.ROOT / unit['run'], 'evaluate', 'PAUSED' if unit['id'] == 'u1' and calls.count('u1') == 1 else 'COMPLETE', 20, 20)
    monkeypatch.setattr(h, 'execute_unit', execute)
    monkeypatch.setattr(h, 'verify_unit', lambda u: verified.append(u['id']))
    monkeypatch.setattr(horizon_results, 'analyze', lambda p: {'fixture': True})
    outputs = []
    monkeypatch.setattr(horizon_results, 'write_results', lambda *a: outputs.append(a))
    h.dispatch(op, plan)
    assert calls == ['u0', 'u1'] and not outputs
    h.dispatch(op, plan)
    assert calls == ['u0', 'u1', 'u1', 'u2']
    assert len(outputs) == 1 and verified.count('u0') == 2
    assert telemetry.read_progress(op)['status'] == 'COMPLETE'
    assert storage.read_json(op / 'cubeplace_budget.json')['session_seconds'] == 12.


def test_worker_records_failure_budget_and_releases_only_own_claim(operation, monkeypatch):
    op, active = operation
    storage.write_json(active, {'operation': str(op)})
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 13.5})
    monkeypatch.setattr(h, 'verify_request', lambda _: {'plan': {}})
    def fail(*args):
        raise RuntimeError('injected unit failure')
    monkeypatch.setattr(h, 'dispatch', fail)
    returned = h.worker(op)
    assert returned['status'] == 'FAILED' and 'injected unit failure' in returned['error']
    assert storage.read_json(op / 'cubeplace_budget.json')['session_seconds'] >= 13.5
    assert not active.exists() and not (op / 'coordinator.claim').exists()


def test_budget_write_failure_still_releases_claim(operation, monkeypatch):
    op, active = operation
    storage.write_json(active, {'operation': str(op)})
    monkeypatch.setattr(h, 'verify_request', lambda _: {'plan': {}})
    write = h.write_json
    def fail(path, *a, **k):
        if path.name == 'cubeplace_budget.json':
            raise OSError('injected ledger failure')
        return write(path, *a, **k)
    monkeypatch.setattr(h, 'write_json', fail)
    assert h.worker(op)['status'] == 'FAILED'
    assert not active.exists() and not (op / 'coordinator.claim').exists()


def test_resume_refuses_live_owner_exhaustion_and_low_disk_without_clearing_stop(operation, monkeypatch):
    op, active = operation
    plan = {'units': [], 'disk_floor_bytes': 500}
    monkeypatch.setattr(h, 'verify_request', lambda _: {'plan': plan})
    storage.write_json(op / 'STOP', {'scope': 'this-operation'})
    storage.write_json(op / 'process.json', {'pid': 1, 'created': 1})
    monkeypatch.setattr(h, 'owner_alive', lambda _: True)
    with pytest.raises(RuntimeError, match='存活'):
        h.resume(op)
    monkeypatch.setattr(h, 'owner_alive', lambda _: False)
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 5400})
    with pytest.raises(RuntimeError, match='耗尽'):
        h.resume(op)
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 100}, replace=True)
    monkeypatch.setattr(h.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match='空间不足'):
        h.resume(op)
    assert (op / 'STOP').exists() and not active.exists()


def test_launch_repeat_does_not_create_second_worker(operation, monkeypatch):
    op, active = operation
    monkeypatch.setattr(h, 'verify_preparation', lambda: {})
    monkeypatch.setattr(h, 'load_plan', lambda **k: {'units': [], 'launch_disk_free_bytes': 1})
    monkeypatch.setattr(h, 'disk_admission', lambda *a, **k: 1000)
    monkeypatch.setattr(operator, 'CONTROL', op)
    monkeypatch.setattr(operator, 'fingerprint', lambda: {})
    calls = []
    monkeypatch.setattr(operator, '_spawn', lambda p, **k: calls.append(p) or {'operation': str(p), 'pid': 1})
    h.launch()
    with pytest.raises(RuntimeError, match='锁'):
        h.launch()
    assert len(calls) == 1


def test_disk_pause_prevents_downstream(operation, monkeypatch):
    op, _ = operation
    storage.write_json(op / 'cubeplace_budget.json', {'session_seconds': 1.})
    plan = {'active_cap_seconds': 5400, 'units': [{'id': 'one', 'run': 'one', 'active_cap_seconds': 10}]}
    monkeypatch.setattr(h, 'verify_request', lambda _: {})
    monkeypatch.setattr(h, 'should_stop', lambda _: False)
    def reject(_):
        raise runtime.Blocked('disk low')
    monkeypatch.setattr(h, 'disk_admission', reject)
    monkeypatch.setattr(h, 'execute_unit', lambda *a: pytest.fail('must not execute'))
    h.dispatch(op, plan)
    assert telemetry.read_progress(op)['pause_reason'] == 'disk_free_below_frozen_floor'
