import json
from manipulation_lab import cubeplace_monitor


def test_observation_reads_state_without_writing_or_controlling(tmp_path, monkeypatch):
    monkeypatch.setattr(cubeplace_monitor, 'inside', lambda p: p)
    monkeypatch.setattr(cubeplace_monitor, 'read_progress', lambda p: None)
    (tmp_path / 'request.json').write_text(json.dumps({'kind': 'cubeplace_memory', 'plan': {'units': []}}))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = cubeplace_monitor.snapshot(tmp_path)
    assert result['heartbeat_age_seconds'] is None
    assert not result['pause_requested']
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
