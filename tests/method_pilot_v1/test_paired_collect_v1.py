"""CPU tests for the S3 paired-material builder: the defect instrument must be able to be wrong.

The pair table feeds tau, so a builder that quietly reports 0.0 for everything would turn an
unmeasurable cohort into a passed gate.  Each test injects a known geometric truth and demands the
number match it, and the built table is handed to the method module's own loader rather than to a
copy of the same checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import m01_paired_collect_v1 as collector  # noqa: E402
from research.generalization import deploy_consistency_v1 as method  # noqa: E402

DELTA = [0.02, 0.0]


def episode(tmp_path, name, positions):
    path = tmp_path / f'{name}.npz'
    np.savez_compressed(path, action_xy=np.asarray(positions, dtype=np.float64))
    return {'id': name, 'seed': 46000, 'cell': 'home' if 'home' in name else 'joint_x_p020',
            'path': str(path)}


def rows(tmp_path, home_positions, shifted_positions, shifted_cell='joint_x_p020', seed=46000):
    home = {'id': 'row_home', 'seed': seed, 'cell': 'home',
            'path': str(tmp_path / 'h.npz')}
    shifted = {'id': 'row_shift', 'seed': seed, 'cell': shifted_cell,
               'path': str(tmp_path / 's.npz')}
    np.savez_compressed(Path(home['path']), action_xy=np.asarray(home_positions, np.float64))
    np.savez_compressed(Path(shifted['path']), action_xy=np.asarray(shifted_positions, np.float64))
    return [home, shifted]


def conditions():
    return [{'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
            {'id': 'joint_x_p020', 'kind': 'joint', 'delta': DELTA},
            {'id': 'joint_x_m020', 'kind': 'joint', 'delta': [-0.02, 0.0]}]


def test_exact_translation_gives_a_zero_residual_and_the_floor_becomes_tau(tmp_path):
    home = [[float(i) / 100.0, 0.0] for i in range(40)]
    shifted = [[x + DELTA[0], y + DELTA[1]] for x, y in home]
    result = collector.pair_defects(home, shifted, DELTA)
    assert result['pairs'], 'an exact translation pair must produce chunk pairs'
    assert all(item['defect_m'] == pytest.approx(0.0, abs=1e-12) for item in result['pairs'])
    table = collector.build_pair_table(rows(tmp_path, home, shifted), conditions())
    assert all(pair['defect_m'] == pytest.approx(0.0, abs=1e-12) for pair in table['pairs'])
    tau = collector.tau_preview(table)
    assert tau['raw_median_m'] == pytest.approx(0.0, abs=1e-12)
    assert tau['tau_m'] == pytest.approx(1e-3) and tau['floor_applied'] is True


def test_injected_known_error_is_measured_not_absorbed(tmp_path):
    home = [[float(i) / 100.0, 0.0] for i in range(40)]
    shifted = [[x + DELTA[0], y + DELTA[1]] for x, y in home]
    # one frame in the FIRST chunk is pushed 3 mm off the hypothesis
    shifted[2][1] += 0.003
    result = collector.pair_defects(home, shifted, DELTA)
    first = result['pairs'][0]
    assert first['defect_m'] == pytest.approx(0.003, abs=1e-9)
    # a 3 mm error at frame 2 lands inside chunk anchor 0 but not at anchor 16
    later = [item for item in result['pairs'] if item['home_frame'] >= 16]
    assert all(item['defect_m'] == pytest.approx(0.0, abs=1e-12) for item in later)


def test_partial_tail_chunks_are_skipped_not_padded(tmp_path):
    home = [[float(i), 0.0] for i in range(20)]
    shifted = [[x + 0.02, 0.0] for x, y in home]
    result = collector.pair_defects(home, shifted, DELTA, chunk=16)
    assert len(result['pairs']) == 5, result  # anchors 0..4 give full 16-row windows
    assert result['skipped'] == 0 or result['shared_frames'] == 20
    short = shifted[:10]
    result2 = collector.pair_defects(home, short, DELTA, chunk=16)
    assert result2['pairs'] == [], 'a 10-row partner cannot form a 16-row chunk'
    assert result2['shared_frames'] == 10


def test_built_table_satisfies_the_method_loader_not_a_copy_of_its_checks(tmp_path):
    home = [[float(i) / 50.0, float(i) / 200.0] for i in range(48)]
    shifted = [[x + DELTA[0], y + DELTA[1]] for x, y in home]
    table = collector.build_pair_table(rows(tmp_path, home, shifted), conditions())
    path = tmp_path / 'PAIR_TABLE.json'
    path.write_text(json.dumps(table), encoding='utf-8')
    loaded = method.load_pair_table(path)          # the consumer's own validator
    assert loaded['schema'] == method.PAIR_TABLE_SCHEMA
    weights = method.arm_weights(loaded, 'VALIDITY_WEIGHTED', tau=1e-3)
    assert weights.shape == (len(loaded['pairs']),)
    assert np.all(np.isfinite(weights))


def test_unmatched_seeds_are_reported_rather_than_quietly_dropped(tmp_path):
    home = [[float(i), 0.0] for i in range(32)]
    lonely = {'id': 'row_lonely', 'seed': 46999, 'cell': 'home', 'path': str(tmp_path / 'l.npz')}
    np.savez_compressed(Path(lonely['path']), action_xy=np.asarray(home, np.float64))
    table = collector.build_pair_table(rows(tmp_path, home, [
        [x + 0.02, 0.0] for x, y in home]) + [lonely], conditions())
    assert table['unmatched'], 'a home row without a partner must be listed'
    assert table['unmatched'][0]['base_reset_seed'] == 46999
    assert table['support']['unmatched_seeds'] == 1
    assert table['support']['pairs'] > 0


def test_certification_fails_one_family_short_of_the_floor(tmp_path):
    home = [[float(i) / 10.0, 0.0] for i in range(32)]
    pairs = []
    for seed in range(23):                      # one below the frozen 24-family floor
        table_rows = rows(tmp_path, home, [[x + 0.02, 0.0] for x, y in home], seed=seed)
        partial = collector.build_pair_table(table_rows, conditions())
        for pair in partial['pairs']:
            pair['family_id'] = f'queue_m1|{seed}'
            pair['base_reset_seed'] = seed
            pair['pair_id'] = f'{pair["family_id"]}|joint_x_p020|{pair["home_frame"]}'
        pairs += partial['pairs']
    table = {'schema': 'm01-paired-cohort-table-v1', 'perturbation_kind': 'joint_translation',
             'pairs': pairs, 'support': {}}
    verdict = collector.certify_table(table, minimum_base_families=24, minimum_pairs=24,
                                      minimum_family_pairs=1)
    assert verdict['certified'] is False and verdict['families'] == 23
    table['pairs'] += [dict(p, family_id='queue_m1|23', base_reset_seed=23,
                            pair_id=f'queue_m1|23|joint_x_p020|{p["home_frame"]}') for p in pairs[:24]]
    verdict = collector.certify_table(table, minimum_base_families=24, minimum_pairs=24,
                                      minimum_family_pairs=1)
    assert verdict['certified'] is True, verdict


def test_zero_quality_pairs_leave_the_eligible_count(tmp_path):
    home = [[float(i), 0.0] for i in range(32)]
    shifted = [[x + 0.02, y + 0.5] for x, y in home]          # a 0.5 m lie in y
    table = collector.build_pair_table(rows(tmp_path, home, shifted), conditions(),
                                       min_defect_for_quality=0.01)
    verdict = collector.certify_table(table, minimum_base_families=1, minimum_pairs=1,
                                      minimum_family_pairs=1)
    assert verdict['eligible'] == 0 and verdict['pairs'] > 0
    assert verdict['certified'] is False, 'a disqualified cohort must not certify'


def test_selection_split_is_disjoint_and_records_unused(tmp_path):
    home = [[float(i), 0.0] for i in range(32)]
    table = collector.build_pair_table(rows(tmp_path, home, [[x + 0.02, 0.0] for x, y in home]),
                                       conditions())
    ids = ['row_home', 'row_shift', 'extra_a', 'extra_b', 'extra_c']
    choice = collector.select_split(table, train_rows=2, validation_rows=1,
                                    train_ids=ids, validation_ids=[])
    assert not set(choice['train_ids']) & set(choice['validation_ids'])
    assert len(choice['unused_ids']) == len(ids) - 3
    splits = {pair['split'] for pair in table['pairs']}
    assert splits <= {'train', 'validation', 'unused'}


def test_pair_plan_gives_one_family_per_base_reset_and_two_attempts_each():
    plan = collector.pair_plan(base_seeds=list(range(46000, 46040)),
                               shifted_kinds=['joint_x_m020', 'joint_x_p020', 'joint_y_m020',
                                              'joint_y_p020'])
    assert plan['families'] == 40 and plan['attempts'] == 80
    assert len({item['family_id'] for item in plan['jobs']}) == 40
    with pytest.raises(ValueError):
        collector.pair_plan(base_seeds=[46000, 46000], shifted_kinds=['joint_x_m020'])


def test_perturbation_kind_is_declared_not_assumed(tmp_path):
    home = [[float(i), 0.0] for i in range(32)]
    table = collector.build_pair_table(rows(tmp_path, home, [[x + 0.02, 0.0] for x, y in home]),
                                       conditions())
    assert {pair['perturbation_kind'] for pair in table['pairs']} == {'joint_translation'}
    for pair in table['pairs']:
        pair['perturbation_kind'] = 'object_translation'
    verdict = collector.certify_table(table, minimum_base_families=1, minimum_pairs=1,
                                      minimum_family_pairs=1)
    assert verdict['certified'] is False and any('mix perturbation kinds' in problem
                                                 for problem in verdict['problems'])
