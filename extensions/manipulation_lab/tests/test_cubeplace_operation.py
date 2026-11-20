import json
import pytest
from manipulation_lab import cubeplace_operation, operator, cubeplace_schedule
from manipulation_lab.storage import digest


def test_frozen_request_rejects_changed_source_and_routes_existing_operator(tmp_path, monkeypatch):
    plan = {'fixture': True, 'stage': 'development'}
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: p)
    monkeypatch.setattr(operator, 'inside', lambda p: p)
    monkeypatch.setattr(operator, 'fingerprint', lambda: {'file': 'current'})
    monkeypatch.setattr(cubeplace_schedule, 'schedule', lambda stage='development': plan)
    request = {'kind': 'cubeplace_memory', 'source': {'file': 'current'}, 'plan': plan, 'plan_hash': digest(plan)}
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(request))
    assert operator.verify_request(tmp_path) == request
    request['source']['file'] = 'old'
    path.write_text(json.dumps(request))
    with pytest.raises(RuntimeError, match='source identity'):
        operator.verify_request(tmp_path)


def test_worker_environment_is_local_and_does_not_mutate_parent(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(cubeplace_operation, 'ROOT', tmp_path)
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: p)
    before = dict(os.environ)
    env = cubeplace_operation.worker_environment()
    assert dict(os.environ) == before
    assert env['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert env['HF_HUB_OFFLINE'] == '1'
    assert env['TORCH_HOME'] == str(tmp_path / '.runtime/torch')


def test_worker_failure_records_budget_and_releases_only_own_claim(tmp_path, monkeypatch):
    import os
    from manipulation_lab import cubeplace_dispatch, storage
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: p)
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    active = tmp_path / 'active.json'
    operation = tmp_path / 'operation'
    operation.mkdir()
    active.write_text(json.dumps({'operation': str(operation)}))
    monkeypatch.setattr(operator, 'ACTIVE', active)
    monkeypatch.setattr(cubeplace_operation, 'verify_request', lambda p: {'plan': {'active_cap_seconds': 14400}})
    (operation / 'cubeplace_budget.json').write_text(json.dumps({'session_seconds': 12.5}))
    prior_stop = os.environ.get('MANIPULATION_LAB_STOP')
    monkeypatch.setenv('MANIPULATION_LAB_RESOURCE_PROFILE', 'unbound_parent_policy')
    def failure(*args, **kwargs):
        assert os.environ['MANIPULATION_LAB_STOP'] == str(operation / 'STOP')
        assert 'MANIPULATION_LAB_RESOURCE_PROFILE' not in os.environ
        raise RuntimeError('fixture failure')
    monkeypatch.setattr(cubeplace_dispatch, 'dispatch', failure)
    with pytest.raises(RuntimeError, match='fixture failure'):
        cubeplace_operation.worker(operation)
    state = json.loads((operation / 'state.json').read_text())
    assert state['status'] == 'FAILED'
    assert 'fixture failure' in state['error']
    assert json.loads((operation / 'cubeplace_budget.json').read_text())['session_seconds'] >= 12.5
    assert not active.exists()
    assert not (operation / 'coordinator.claim').exists()
    assert os.environ.get('MANIPULATION_LAB_STOP') == prior_stop
    assert os.environ['MANIPULATION_LAB_RESOURCE_PROFILE'] == 'unbound_parent_policy'


def test_exhausted_session_requests_stop_without_resetting_budget(tmp_path, monkeypatch):
    from manipulation_lab import cubeplace_dispatch, storage
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: p)
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    active = tmp_path / 'active.json'
    operation = tmp_path / 'operation'
    operation.mkdir()
    active.write_text(json.dumps({'operation': str(operation)}))
    monkeypatch.setattr(operator, 'ACTIVE', active)
    monkeypatch.setattr(cubeplace_operation, 'verify_request', lambda p: {'plan': {'active_cap_seconds': 10}})
    (operation / 'cubeplace_budget.json').write_text(json.dumps({'session_seconds': 10.}))
    def stopped(*args, **kwargs):
        import time
        deadline = time.monotonic() + 2
        while not (operation / 'STOP').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert (operation / 'STOP').exists()
        (operation / 'progress.json').write_text(json.dumps({'status': 'BUDGET_EXHAUSTED'}))
        return {'complete': False}
    monkeypatch.setattr(cubeplace_dispatch, 'dispatch', stopped)
    returned = cubeplace_operation.worker(operation)
    assert returned['status'] == 'BUDGET_EXHAUSTED'
    assert json.loads((operation / 'cubeplace_budget.json').read_text())['session_seconds'] >= 10
    assert json.loads((operation / 'state.json').read_text())['status'] == 'BUDGET_EXHAUSTED'


def test_budget_write_failure_requests_stop_and_cannot_complete(tmp_path, monkeypatch):
    import time
    from manipulation_lab import cubeplace_dispatch, storage, runtime
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: p)
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    active = tmp_path / 'active.json'
    operation = tmp_path / 'operation'
    operation.mkdir()
    active.write_text(json.dumps({'operation': str(operation)}))
    monkeypatch.setattr(operator, 'ACTIVE', active)
    monkeypatch.setattr(cubeplace_operation, 'verify_request', lambda p: {'plan': {'active_cap_seconds': 14400}})
    original_write = cubeplace_operation.write_json
    def broken_budget(path, value, **kwargs):
        if path.name == 'cubeplace_budget.json':
            raise OSError('fixture budget write failed')
        return original_write(path, value, **kwargs)
    monkeypatch.setattr(cubeplace_operation, 'write_json', broken_budget)
    def wait_for_stop(*args, **kwargs):
        deadline = time.monotonic() + 2
        while not runtime._signal_stop.is_set() and time.monotonic() < deadline:
            time.sleep(.01)
        assert runtime._signal_stop.is_set()
        return {'complete': False}
    monkeypatch.setattr(cubeplace_dispatch, 'dispatch', wait_for_stop)
    try:
        with pytest.raises(RuntimeError, match='budget meter failed'):
            cubeplace_operation.worker(operation)
        assert json.loads((operation / 'state.json').read_text())['status'] == 'FAILED'
    finally:
        runtime._signal_stop.clear()


def test_interrupted_commits_are_preserved_and_committed_units_unchanged(tmp_path, monkeypatch):
    from pathlib import Path
    from manipulation_lab import storage
    monkeypatch.setattr(cubeplace_operation, 'ROOT', tmp_path)
    monkeypatch.setattr(cubeplace_operation, 'inside', lambda p: Path(p))
    monkeypatch.setattr(storage, 'inside', lambda p: Path(p))
    operation = tmp_path / 'operation'
    operation.mkdir()
    unit = tmp_path / 'run/units'
    pending = unit / '.pending-000'
    pending.mkdir(parents=True)
    (pending / 'trace.bin').write_bytes(b'interrupted evidence')
    complete = unit / '000'
    complete.mkdir()
    (complete / 'trace.bin').write_bytes(b'committed evidence')
    rows = cubeplace_operation.preserve_interrupted_commits(operation, {'units': [{'id': 'CP1', 'run': 'run'}]})
    assert len(rows) == 1
    assert not pending.exists()
    assert (Path(rows[0]['preserved_at']) / 'trace.bin').read_bytes() == b'interrupted evidence'
    assert (complete / 'trace.bin').read_bytes() == b'committed evidence'
