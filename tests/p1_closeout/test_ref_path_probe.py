"""CPU-only tests; no episode, no GPU, and F3/F4 artifacts are read but never written."""
import json
from pathlib import Path

import pytest

from research.ref_path_probe import config

RULES = {'path_divergence_confirmed': 'r1', 'ambiguous': 'r2', 'path_equivalent': 'r3'}


@pytest.fixture(scope='module')
def outcomes():
    return config.f3_outcomes()


def test_selection_takes_every_f3_success_and_the_first_ten_failures_by_seed(outcomes):
    wins, losses = config.selection(outcomes)
    assert wins == sorted(seed for seed, item in outcomes.items() if item['success'])
    assert losses == sorted(seed for seed, item in outcomes.items() if not item['success'])[:10]
    assert len(set(wins) & set(losses)) == 0
    assert all(outcomes[seed]['success'] for seed in wins)
    assert all(not outcomes[seed]['success'] for seed in losses)
    thin = {seed: item for seed, item in list(outcomes.items())[:9]}
    with pytest.raises(ValueError, match='too small'):
        config.selection(thin)


def test_the_paths_under_test_are_pinned_to_the_bytes_that_actually_ran(outcomes):
    pinned = config.pinned()
    assert pinned['f4_evaluate_py_as_run_by_f4'] == pinned['f4_evaluate_py_on_disk']
    assert pinned['rollout_py_as_run_by_f3'] == pinned['rollout_py_on_disk']
    assert len(pinned['fte_endpoint_sha256']) == 64
    assert pinned['fte_endpoint_file'].startswith('fte_head_full_003000')


def test_verdict_applies_the_frozen_thresholds_without_ambularity():
    for count, label in ((0, 'path_divergence_confirmed'), (2, 'path_divergence_confirmed'),
                         (3, 'ambiguous'), (7, 'ambiguous'), (8, 'path_equivalent'),
                         (18, 'path_equivalent')):
        assert config.verdict(count, 0, 18, RULES)['reading'] == label, count


def test_validate_refuses_a_moved_f3_receipt_and_a_moved_input(tmp_path, monkeypatch, outcomes):
    # build a real contract in a scratch plan directory so nothing of F3/F4 is touched
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    built = config.prepare()
    assert built['episodes'] == len(built['strata']['f3_successes']) + 10
    assert config.validate(built)  # the launched bytes really do validate

    moved = json.loads(json.dumps(built))
    moved['hashes']['fte_action_stats'] = '0' * 64
    from research.p1_closeout.contract import digest
    moved['digest'] = digest({k: v for k, v in moved.items() if k != 'digest'})
    with pytest.raises(ValueError, match='probe input drift'):
        config.validate(moved)

    stale = json.loads(json.dumps(built))
    seed = str(stale['strata']['f3_successes'][0])
    stale['pinned_receipt_sha256'][seed] = 'f' * 64
    stale['digest'] = digest({k: v for k, v in stale.items() if k != 'digest'})
    with pytest.raises(ValueError, match='F3 receipt changed underneath the probe'):
        config.validate(stale)


def test_prepare_refuses_when_the_f4_path_file_has_drifted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    real = config.pinned

    def drifted():
        value = real()
        value['f4_evaluate_py_on_disk'] = '1' * 64
        return value

    monkeypatch.setattr(config, 'pinned', drifted)
    with pytest.raises(ValueError, match='no longer the one used'):
        config.prepare()
