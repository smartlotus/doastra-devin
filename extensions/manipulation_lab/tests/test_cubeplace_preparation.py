import pytest
from manipulation_lab import cubeplace_operation, cubeplace_schedule


def test_launch_without_acceptance_never_spawns(tmp_path, monkeypatch):
    from manipulation_lab import operator
    monkeypatch.setattr(cubeplace_schedule, 'CONFIG_ROOT', tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('Launch without verified preparation must not spawn')
    monkeypatch.setattr(operator, '_spawn', forbidden)
    with pytest.raises(RuntimeError, match='Missing preparation acceptance'):
        cubeplace_operation.launch()
