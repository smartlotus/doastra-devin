"""End-to-end CPU proof: collected pairs -> pair table -> the protocol's own admission path.

This chain is what M00 depends on, and it was previously only reachable after a real collection run:
the protocol's `pair_material_state` passed a documentation key into `pair_material_report`, which
would have raised TypeError the moment a pair table existed - i.e. after the GPU hours were spent.
These tests exercise the fixed path with synthetic expert traces (no GPU, no rollout).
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

from research.generalization import deploy_consistency_v1 as method  # noqa: E402
from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402
from research.generalization import m01_paired_collect_v1 as builder  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
import l1_m01_paired_collect_v1 as collector  # noqa: E402

CONDITIONS = [
    {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
    {'id': 'joint_x_p020', 'kind': 'joint', 'delta': [0.02, 0.0]},
    {'id': 'joint_x_m020', 'kind': 'joint', 'delta': [-0.02, 0.0]},
    {'id': 'joint_y_p020', 'kind': 'joint', 'delta': [0.0, 0.02]},
    {'id': 'joint_y_m020', 'kind': 'joint', 'delta': [0.0, -0.02]},
]


def fake_expert_episode(tmp_path, name, positions):
    path = tmp_path / f'{name}.npz'
    np.savez_compressed(path, action_xy=np.asarray(positions, dtype=np.float64))
    return path


def collected_rows(tmp_path, *, families, defect_m=0.0004):
    """Each base seed gets a home row and one joint-translated row with a systematic defect.

    The defect is applied to every frame, because that is what a real expert shortfall looks like:
    the planner did not travel the declared distance at all, rather than being off by 0.4 mm in one
    frame only.
    """
    rows = []
    kinds = ['joint_x_p020', 'joint_x_m020', 'joint_y_p020', 'joint_y_m020']
    lookup = {item['id']: item for item in CONDITIONS}
    for index in range(families):
        seed = 46000 + index
        kind = kinds[index % len(kinds)]
        delta = lookup[kind]['delta']
        base = [[float(i) / 400.0, float(i) / 900.0] for i in range(48)]
        shifted = [[x + delta[0], y + delta[1] + (defect_m if 'y' not in kind else -defect_m)]
                   for i, (x, y) in enumerate(base)]
        if 'y' in kind:
            shifted = [[x + delta[0] + defect_m, y + delta[1]] for x, y in base]
        rows.append({'id': f'home_{seed}', 'seed': seed, 'cell': 'home',
                     'path': str(fake_expert_episode(tmp_path, f'home_{seed}', base))})
        rows.append({'id': f'shift_{seed}', 'seed': seed, 'cell': kind,
                     'path': str(fake_expert_episode(tmp_path, f'shift_{seed}', shifted))})
    return rows


def write_table(tmp_path, rows, name='PAIR_TABLE_queue_m1.json'):
    table = builder.build_pair_table(rows, CONDITIONS)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table), encoding='utf-8')
    return table, path


def test_collection_jobs_pair_each_seed_with_exactly_two_conditions():
    jobs = collector.collection_jobs(base_seeds=list(range(46000, 46010)),
                                     shifted_kinds=['target_x_p020', 'target_y_m020'])
    assert len(jobs) == 20
    per_seed = {}
    for job in jobs:
        per_seed.setdefault(job['seed'], set()).add(job['condition']['id'])
    assert len(per_seed) == 10
    assert all(len(states) == 2 and 'home' in states for states in per_seed.values())
    for job in jobs:
        if job['condition']['id'] != 'home':
            assert job['condition']['kind'] == 'target', 'the registry kind must be carried through'


def test_duplicate_base_seeds_are_refused():
    with pytest.raises(ValueError, match='may appear only once'):
        collector.collection_jobs(base_seeds=[46000, 46000], shifted_kinds=['target_x_p020'])


def test_admission_path_reads_collected_material_without_crashing(tmp_path, monkeypatch):
    """The regression this file exists for: PAIR_FLOORS carried a non-parameter 'source' key."""
    rows = collected_rows(tmp_path, families=30)
    table, path = write_table(tmp_path, rows)
    monkeypatch.setattr(protocol, 'ROOT', tmp_path)
    state = protocol.pair_material_state(bundle=None, pair_table=path)
    assert state['pair_table_present'] is True
    assert 'failures' in state and not isinstance(state['material'], str)
    assert state['tau']['raw_median_m'] == pytest.approx(0.0004, rel=0.3), state['tau']
    assert state['material']['verdict'] == 'SUFFICIENT', state['failures']
    assert state['verdict'] == 'SUFFICIENT', state['failures']


def test_material_below_the_family_floor_is_refused_not_rescaled(tmp_path, monkeypatch):
    rows = collected_rows(tmp_path, families=10)          # below the frozen 24
    _, path = write_table(tmp_path, rows, name='PAIR_TABLE_small.json')
    monkeypatch.setattr(protocol, 'ROOT', tmp_path)
    state = protocol.pair_material_state(bundle=None, pair_table=path)
    assert state['verdict'] == protocol.METHOD_NOT_ADMITTED
    assert any('families' in failure for failure in state['failures']), state['failures']


def test_a_translation_that_was_never_achieved_measures_a_real_defect(tmp_path):
    rows = collected_rows(tmp_path, families=26, defect_m=0.05)
    table, _ = write_table(tmp_path, rows, name='PAIR_TABLE_dirty.json')
    defects = [pair['defect_m'] for pair in table['pairs']]
    assert min(defects) > 0.01, 'a systematic 50 mm shortfall must not read as clean anywhere'
    weights = method.arm_weights(method.load_pair_table(
        tmp_path / 'PAIR_TABLE_dirty.json'), 'VALIDITY_WEIGHTED', tau=1e-3)
    assert float(weights.max()) < 1.0, 'weighting must degrade on material that missed the mark'


def test_cost_receipt_is_absence_aware():
    receipt = collector.cost_receipt(rows=[], elapsed_seconds=12.5, families=0)
    assert receipt['seconds_per_accepted_attempt'] is None
    assert 'cost stays unmeasured' in receipt['note']
    receipt = collector.cost_receipt(rows=[1] * 25, elapsed_seconds=50.0, families=13)
    assert receipt['seconds_per_accepted_attempt'] == pytest.approx(2.0)


def test_a_shifted_partner_outside_the_accepted_cells_is_refused_before_any_rollout():
    """The joint_/target_ contradiction, caught by reading the two definitions against each other."""
    problems = builder.cohort_plan_problems(shifted_kinds=['joint_x_m020', 'joint_y_p020'],
                                           base_reset_families=40)
    assert problems and 'outside the accepted training cells' in problems[0]
    assert builder.cohort_plan_problems(
        shifted_kinds=list(protocol.COLLECTION_CELL_MIX['shifted_kinds']),
        base_reset_families=protocol.COLLECTION_CELL_MIX['base_reset_families']) == [], \
        'the shipped mix must satisfy the guard it exists to protect'
    with pytest.raises(ValueError, match='outside the accepted training cells'):
        collector.collection_jobs(base_seeds=[46000, 46001], shifted_kinds=['joint_x_p020'])


def test_the_family_split_keeps_pairs_inside_one_partition():
    jobs = collector.collection_jobs(base_seeds=list(range(46000, 46040)),
                                     shifted_kinds=list(
                                         protocol.COLLECTION_CELL_MIX['shifted_kinds']))
    by_seed = {}
    for job in jobs:
        by_seed.setdefault(job['seed'], set()).add((job['condition']['id'], job['split']))
    assert len(by_seed) == 40
    for seed, entries in by_seed.items():
        splits = {split for _, split in entries}
        assert len(splits) == 1, f'family {seed} straddles splits: {entries}'
        assert len(entries) == 2
    trains = sum(1 for seed, entries in by_seed.items()
                 if next(iter({s for _, s in entries})) == 'train')
    assert trains == collector.TRAIN_FAMILIES == 30


def test_a_pair_crossing_the_split_boundary_is_refused_not_silently_relabelled(tmp_path):
    home = [[float(i) / 400.0, 0.0] for i in range(32)]
    shifted = [[x + 0.02, y] for x, y in home]
    rows = [{'id': 'h1', 'seed': 46000, 'cell': 'home', 'split': 'train',
             'path': str(fake(tmp_path, 'h', home))},
            {'id': 's1', 'seed': 46000, 'cell': 'target_x_p020', 'split': 'validation',
             'path': str(fake(tmp_path, 's', shifted))}]
    table = builder.build_pair_table(rows, [
        {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
        {'id': 'target_x_p020', 'kind': 'target', 'delta': [0.02, 0.0]}])
    assert table['pairs'] == [], 'a cross-split pair must not enter the table'
    assert any('crosses splits' in str(item.get('reason')) for item in table['unmatched']), \
        table['unmatched']


def test_a_target_pair_is_declared_as_a_target_translation_not_a_joint_one(tmp_path):
    home = [[float(i) / 400.0, 0.0] for i in range(32)]
    shifted = [[x + 0.02, y] for x, y in home]
    rows = [{'id': 'h2', 'seed': 46001, 'cell': 'home', 'split': 'train',
             'path': str(fake(tmp_path, 'h2', home))},
            {'id': 's2', 'seed': 46001, 'cell': 'target_y_m020', 'split': 'train',
             'path': str(fake(tmp_path, 's2', [[x, y - 0.02] for x, y in home]))}]
    table = builder.build_pair_table(rows, [
        {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
        {'id': 'target_y_m020', 'kind': 'target', 'delta': [0.0, -0.02]}])
    assert {pair['perturbation_kind'] for pair in table['pairs']} == {'target_translation'}
    assert {pair['split'] for pair in table['pairs']} == {'train'}


def fake(tmp_path, name, positions):
    path = tmp_path / f'{name}.npz'
    np.savez_compressed(path, action_xy=np.asarray(positions, dtype=np.float64))
    return path


def test_steps_table_orders_collection_before_a_recomputed_admission():
    steps = json.loads((ROOT / 'reports/l1_s1_s2_s3_chain_20261001/CHAIN_STEPS.json')
                       .read_text(encoding='utf-8-sig'))['steps']
    order = [step['id'] for step in steps]
    assert order.index('s3_paired_collection') < order.index('s3_admission')
    assert order.index('s3_admission') < order.index('s3_method_pilot_campaign')
    admission = steps[order.index('s3_admission')]
    assert admission['done_when'] is None, 'admission must be recomputed after collection'
    campaign = steps[order.index('s3_method_pilot_campaign')]
    assert campaign['requires_admitted']['equals'] == ['METHOD_ADMITTED']
