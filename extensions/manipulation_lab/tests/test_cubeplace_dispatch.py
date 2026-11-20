import json
import os
from pathlib import Path

from manipulation_lab import cubeplace_dispatch, runtime, storage, telemetry


def test_pause_stops_downstream_and_recovery_skips_committed_unit(tmp_path, monkeypatch):
    operation = tmp_path / 'operation'
    operation.mkdir()
    units = [{'id': 'first', 'run': 'first', 'active_cap_seconds': 10, 'kind': 'materials'},
             {'id': 'second', 'run': 'second', 'active_cap_seconds': 10, 'kind': 'materials'}]
    plan = {'stage': 'development', 'active_cap_seconds': 100, 'units': units}
    (operation / 'request.json').write_text(json.dumps({'plan': plan}))
    (operation / 'coordinator.claim').write_text(json.dumps({'pid': os.getpid()}))
    monkeypatch.setattr(cubeplace_dispatch, 'ROOT', tmp_path)
    monkeypatch.setattr(cubeplace_dispatch, 'inside', lambda p: Path(p))
    monkeypatch.setattr(storage, 'inside', lambda p: Path(p))
    monkeypatch.setattr(telemetry, 'inside', lambda p: Path(p))
    monkeypatch.setattr(cubeplace_dispatch, 'schedule', lambda stage: plan)
    monkeypatch.setattr(runtime, 'owner_alive', lambda token: True)
    monkeypatch.setattr(cubeplace_dispatch, 'should_stop', lambda p: False)
    monkeypatch.setattr(cubeplace_dispatch, 'durable_elapsed', lambda p: 0.)
    verified, calls = [], []
    monkeypatch.setattr(cubeplace_dispatch, 'verify_unit', lambda unit: verified.append(unit['id']))
    def execute(unit_id, **options):
        calls.append((unit_id, options['resume']))
        path = tmp_path / unit_id
        path.mkdir(exist_ok=True)
        (path / 'manifest.json').write_text('{}')
        (path / 'progress.json').write_text(json.dumps({'status': 'COMPLETE' if unit_id == 'first' else 'PAUSED'}))
    monkeypatch.setattr(cubeplace_dispatch, 'execute_unit', execute)
    result = cubeplace_dispatch.dispatch(operation)
    assert result == {'complete': False, 'next_unit': 'second'}
    assert calls == [('first', False), ('second', False)]
    calls.clear()
    cubeplace_dispatch.dispatch(operation, resume=True)
    assert calls == [('second', True)]
    assert verified.count('first') == 2
