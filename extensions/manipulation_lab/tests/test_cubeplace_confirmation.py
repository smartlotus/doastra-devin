import json
import pytest
from manipulation_lab import cubeplace_confirmation, cubeplace_operation


def test_unfinished_development_cannot_admit_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(cubeplace_confirmation, 'inside', lambda p: p)
    monkeypatch.setattr(cubeplace_operation, 'verify_request', lambda p: {'plan': {'stage': 'development'}})
    (tmp_path / 'state.json').write_text(json.dumps({'status': 'PAUSED'}))
    with pytest.raises(ValueError, match='not complete'):
        cubeplace_confirmation.admission(tmp_path)


def test_completed_label_does_not_bypass_failed_material_evidence(tmp_path, monkeypatch):
    from manipulation_lab import cubeplace_dispatch
    monkeypatch.setattr(cubeplace_confirmation, 'inside', lambda p: p)
    monkeypatch.setattr(cubeplace_operation, 'verify_request', lambda p: {
        'plan': {'stage': 'development', 'units': [{'id': 'CP1', 'kind': 'materials'}]}})
    (tmp_path / 'state.json').write_text(json.dumps({'status': 'COMPLETE'}))
    def invalid(unit):
        raise ValueError('Material evidence invalid')
    monkeypatch.setattr(cubeplace_dispatch, 'verify_unit', invalid)
    with pytest.raises(ValueError, match='Material evidence invalid'):
        cubeplace_confirmation.admission(tmp_path)
