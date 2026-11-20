"""CPU-only tests for step 3. No GPU, no training; F4 artifacts are read, never written."""
import json
from pathlib import Path

import pytest

from research.recipe_stability import config

RULES = {'recipe_was_the_confound': 'r1', 'negative_robust_to_budget': 'r2', 'control_still_at_floor': 'r3'}
BASE = {'uniform_dense_6101': {'successes': 9, 'states': 20},
        'execution_aligned_6101': {'successes': 1, 'states': 20},
        'uniform_dense_6102': {'successes': 0, 'states': 20},
        'execution_aligned_6102': {'successes': 0, 'states': 20}}


def as_cfg():
    return {'train': {'updates': 9000}, 'reading_rule': RULES, 'f4_baseline_at_3000_updates': BASE}


def results(uniform_6101, aligned_6101, uniform_6102, aligned_6102):
    return {'uniform_dense_6101': {'successes': uniform_6101}, 'execution_aligned_6101': {'successes': aligned_6101},
            'uniform_dense_6102': {'successes': uniform_6102}, 'execution_aligned_6102': {'successes': aligned_6102}}


def test_a_tie_is_not_a_win_and_the_floor_takes_priority():
    assert config.reading(results(9, 10, 5, 5), as_cfg())['reading'] == 'negative_robust_to_budget'
    assert config.reading(results(9, 11, 0, 3), as_cfg())['reading'] == 'control_still_at_floor'
    assert config.reading(results(6, 9, 4, 7), as_cfg())['reading'] == 'recipe_was_the_confound'
    assert config.reading(results(9, 4, 5, 2), as_cfg())['reading'] == 'negative_robust_to_budget'
    assert config.reading(results(9, 9, 5, 6), as_cfg())['reading'] == 'negative_robust_to_budget'


def test_the_f4_machine_files_are_pinned_to_the_bytes_that_ran():
    pinned = config.pinned()
    assert pinned['f4_machine_as_run'] == pinned['f4_machine_on_disk']
    assert len(pinned['dense_cache_manifest_sha256']) == 64
    assert pinned['f4_train_updates'] == 3000


def test_f4_reference_arms_share_one_physical_state_set():
    baseline = config.f4_baseline()
    assert len({tuple(item['states_sha']) for item in baseline.values()}) == 1
    assert all(item['states'] == 20 for item in baseline.values())
    assert baseline['uniform_dense_6101']['successes'] == 9
    assert baseline['execution_aligned_6101']['successes'] == 1


def test_prepare_locks_the_budget_change_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    cfg = config.prepare()
    assert cfg['changed_vs_f4'] == ['train updates 3000 -> 9000']
    assert cfg['train']['updates'] == 9000
    assert cfg['episodes'] == 80 and cfg['evaluation']['modes'] == ['h6']
    assert cfg['feature_dim'] == 266 and Path(cfg['action_stats']).name == 'ACTION_STATS.json'
    # F4's own train() and evaluate.F4Server read these keys off the contract; a missing one killed the
    # first launch attempt, so the reused shape is asserted rather than assumed.
    for key in ('fte_bridge', 'dense_cache', 'action_stats', 'train', 'caps', 'feature_dim', 'digest'):
        assert key in cfg, key
    from research.f4_learning import config as f4
    assert cfg['fte_bridge'] == f4.load()['fte_bridge']
    assert cfg['train']['updates'] == 9000 and cfg['fte_bridge']['train_updates'] == 3000
    config.validate(cfg)

    moved = json.loads(json.dumps(cfg))
    moved['f4_baseline_at_3000_updates']['uniform_dense_6101']['successes'] = 10
    from research.p1_closeout.contract import digest
    moved['digest'] = digest({k: v for k, v in moved.items() if k != 'digest'})
    with pytest.raises(ValueError, match='reference outcomes changed underneath'):
        config.validate(moved)


def test_a_changed_f4_machine_file_refuses_to_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    real = config.pinned

    def drifted():
        value = real()
        value['f4_machine_on_disk']['research/f4_learning/train.py'] = '2' * 64
        return value

    monkeypatch.setattr(config, 'pinned', drifted)
    with pytest.raises(ValueError, match='cannot reuse it as the same recipe'):
        config.prepare()
