"""CPU-only tests for step 4. No GPU, no episodes; prior pools are read but never written."""
import json
from pathlib import Path

import pytest

from research.pool_confirmation import config


def _pool(used, fragment):
    matches = [seeds for name, seeds in used.items() if fragment in name]
    assert len(matches) == 1, (fragment, sorted(used))
    return matches[0]


def test_the_confirmation_pool_is_disjoint_from_every_prior_mainline_pool():
    used = config.prior_pools()
    flat = {seed for seeds in used.values() for seed in seeds}
    assert config.BASE not in flat
    assert len(used) >= 20, 'the scan must cover the whole lineage, not a hand-picked few'
    proof = config.disjointness(list(range(config.BASE, config.BASE + config.STATES)))
    assert proof['disjoint'] is True and proof['overlap_with_prior_pools'] == []
    assert proof['probe_window_free'] is True
    stolen = [_pool(used, 'ensemble_split')[0], _pool(used, 'f4_learning')[0], _pool(used, 'feedback_cycle')[0]]
    outcome = config.disjointness(stolen)
    assert outcome['disjoint'] is False
    assert set(outcome['overlap_with_prior_pools']) == set(stolen)
    assert any('execution_split' not in name for name in used)
    assert 'F2 embedded in its contract' in used


def test_reading_table_covers_the_floor_before_testing_the_thresholds():
    def model(h6, te, te_h1):
        return {'te_minus_h6': {'difference_pp': te}, 'te_minus_h1': {'difference_pp': te_h1}}
    rules = {'confirmed': 'r1', 'not_confirmed': 'r2',
             'pool_at_floor': 'this pool cannot express the contrast, spend no further budget'}
    good = {'6101': model(8, 0.0, 37.5), '6102': model(10, 2.5, 30.0)}
    rates = {'6101': {'baseline_h6': 8, 'baseline_h1': 1, 'baseline_te': 8},
             '6102': {'baseline_h6': 10, 'baseline_h1': 2, 'baseline_te': 12}}
    assert config.reading(good, rates, rules)['reading'] == 'confirmed'
    weak = dict(good, **{'6102': model(10, 2.5, 9.0)})
    assert config.reading(weak, rates, rules)['reading'] == 'not_confirmed'
    drift = dict(good, **{'6101': model(8, 15.0, 37.5)})
    assert config.reading(drift, rates, rules)['reading'] == 'not_confirmed'
    floor_rates = {'6101': {'baseline_h6': 1}, '6102': {'baseline_h6': 0}}
    assert config.reading(good, floor_rates, rules)['reading'] == 'pool_at_floor'
    assert config.reading(good, floor_rates, rules)['rule'] == rules['pool_at_floor']


def test_prepare_freezes_the_protocol_and_validates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    cfg = config.prepare()
    assert cfg['episodes'] == 3 * 40 * 2 and cfg['states'] == 40
    assert cfg['modes'] == {'baseline_h6': 'h6', 'baseline_h1': 'h1', 'baseline_te': 'h1_te'}
    assert cfg['inference_seed_rule'].startswith('1000000 + reset_seed')
    assert cfg['hashes']['rollout_py'] == cfg['hashes']['rollout_py_as_run_by_f3']
    assert cfg['teacher_action_queries'] == 0 and cfg['new_training_updates'] == 0
    config.validate(cfg)


def test_validate_refuses_a_moved_rollout_and_a_recycled_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PLAN', tmp_path)
    monkeypatch.setattr(config, 'RUN', tmp_path / 'run')
    cfg = config.prepare()
    real = config.pinned

    def drifted():
        value = real()
        value['rollout_py'] = '3' * 64
        return value

    monkeypatch.setattr(config, 'pinned', drifted)
    with pytest.raises(ValueError, match='drift'):
        config.validate(cfg)
    monkeypatch.setattr(config, 'pinned', real)

    root = tmp_path / 'run'
    root.mkdir(parents=True, exist_ok=True)
    recycled = {'base_seed': config.BASE,
                'resets': [{'seed': seed, 'initial_state_sha256': 'x'}
                           for seed in range(config.BASE, config.BASE + config.STATES)]}
    stolen_seed = sorted({seed for seeds in config.prior_pools().values() for seed in seeds})[0]
    recycled['resets'][0]['seed'] = stolen_seed
    common_write = Path(root / 'RESETS_MATERIALIZED.json')
    common_write.write_text(json.dumps(recycled), encoding='utf-8')
    with pytest.raises(ValueError, match='overlaps an earlier pool'):
        config.validate(cfg)
    short = json.loads(json.dumps(recycled))
    short['resets'] = short['resets'][:20]
    Path(root / 'RESETS_MATERIALIZED.json').write_text(json.dumps(short), encoding='utf-8')
    with pytest.raises(ValueError, match='identity mismatch'):
        config.validate(cfg)


def test_the_stage_never_counts_its_own_newly_written_pool_as_a_prior_pool():
    """Regression: the scan once included this run's own RESETS_MATERIALIZED.json, which made every
    freshly materialized seed look reused and failed the launch with a 40-seed 'overlap'."""
    used = config.prior_pools()
    assert not [name for name in used if 'pool_confirmation' in name.replace('', '/')]
    own = Path(config.RUN) / 'RESETS_MATERIALIZED.json'
    if own.exists():
        payload = json.loads(own.read_text(encoding='utf-8'))
        seeds = [entry['seed'] for entry in payload['resets']]
        proof = config.disjointness(seeds)
        assert proof['overlap_with_prior_pools'] == []
        assert proof['disjoint'] is True
