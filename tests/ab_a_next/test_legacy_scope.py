import json
from pathlib import Path

import pytest

from research.ab_a_next import prepare_legacy_scope as legacy


def test_finite_scope_and_numeric_union():
    scope, files = legacy.build()
    assert scope['numeric_seed_count'] == 9420
    assert scope['new_numeric_seed_count'] == 382
    assert scope['new_numeric_seed_ranges'] == legacy.NEW_RANGES
    assert len(scope['pools']) == 7
    assert json.loads(files['LEGACY_SCOPE.json']) == scope
    assert all(key in files for pool in scope['pools'] for key in pool['source_ids'])
    assert not scope['inputs_pinned'] and not scope['coverage_complete']
    assert not scope['original_execution_context_fully_reconstructed']


def test_inclusive_boundaries_and_no_numeric_parameter_mining():
    scope, _ = legacy.build()
    expected = [(20261002, 20261202), (20261101, 20261301),
                (20261201, 20261401), (20270101, 20270301),
                (20261301, 20261501), (20310001, 20310501), (20320001, 20320501)]
    assert [(p['low'], p['high']) for p in scope['pools']] == expected
    projected = legacy.seed_set(expected)
    assert not projected.intersection({6101, 6102, 5101, 5102, 200, 500, 1000, 20440})
    assert all(p['projection_role'] == legacy.ROLE for p in scope['pools'])
    assert len(scope['shifted_conditions']) == 4
    assert scope['shifted_pool_labels'] == ['G03', 'G04', 'G05', 'G05R']


def test_rejects_changed_source_bytes(monkeypatch):
    original = Path.read_bytes

    def changed(path):
        raw = original(path)
        return raw + b' ' if path.as_posix().endswith(legacy.FRESH) else raw

    monkeypatch.setattr(Path, 'read_bytes', changed)
    with pytest.raises(ValueError, match='Source byte identity differs'):
        legacy.build()
