"""CPU tests for the S3 binder: it must refuse short material and never leak held-out rows.

The binder sits between collection and the freeze, so its failure modes matter more than its happy
path: a cohort that cannot supply the declared train/validation scope, a split sharing a family, or a
dropped registered cell must end the version rather than be quietly re-picked.  These tests fabricate
run directories under a temp path and assert nothing is written.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402
from research.generalization import m01_paired_bind_v1 as binder  # noqa: E402

CELLS = list(protocol.COHORT_CELLS)


def rows(count, *, start=0, cell='home', split='train', seed_step=1):
    return [{'id': f'e{start + index}', 'seed': 46000 + (start + index) * seed_step,
             'cell': cell, 'split': split, 'path': f'episodes/e{start + index}.npz'}
            for index in range(count)]


def full_cohort(train=40, validation=12):
    """A balanced fabricated cohort: every registered cell appears in both splits."""
    episodes = []
    index = 0
    for cell in CELLS:
        episodes += rows(max(1, train // len(CELLS)), start=index, cell=cell)
        index += train // len(CELLS) + 2
        episodes += rows(max(1, validation // len(CELLS)), start=index, cell=cell, split='validation')
        index += validation // len(CELLS) + 2
    return episodes


def test_selection_is_the_frozen_hash_order_not_a_choice():
    episodes = full_cohort(train=400, validation=120)
    train, validation, unused, problems = binder.select_rows(
        episodes, train_rows=32, validation_rows=10, required_cells=CELLS)
    assert problems == [], problems
    expected = sorted(episodes, key=lambda r: hashlib.sha256(str(r['id']).encode()).hexdigest())
    assert [r['id'] for r in train] == [r['id'] for r in expected
                                        if r['split'] == 'train'][:32]
    assert unused and len(unused) == len(episodes) - 42
    assert set(train[0].keys()) <= {'id', 'seed', 'cell', 'split', 'path'}


def test_a_short_partition_ends_the_version_instead_of_being_refilled():
    episodes = full_cohort(train=10, validation=10)
    _train, _validation, _unused, problems = binder.select_rows(
        episodes, train_rows=protocol.TRAIN_PER_COHORT,
        validation_rows=protocol.VALIDATION_PER_COHORT, required_cells=CELLS)
    assert any('train pool' in problem for problem in problems), problems


def test_a_family_shared_across_splits_is_refused():
    episodes = full_cohort(train=400, validation=120)
    train, _validation, _unused, problems = binder.select_rows(
        episodes, train_rows=32, validation_rows=10, required_cells=CELLS)
    assert problems == [], problems
    # collide deliberately with a row the frozen order actually selected, otherwise a different
    # (also valid) check fires first and this one stays untested
    selected_validation = sorted(
        [r for r in episodes if r['split'] == 'validation'],
        key=binder.order_key)[:protocol.VALIDATION_PER_COHORT]
    selected_validation[0]['seed'] = train[0]['seed']
    _train, _validation, _unused, problems = binder.select_rows(
        episodes, train_rows=32, validation_rows=10, required_cells=CELLS)
    assert any('shared between train and validation' in problem for problem in problems), problems
    # and the leak must not be silently tolerated by keeping the other check honest as well
    assert any('share one family inside a split' in problem or
               'shared between train and validation' in problem for problem in problems), problems


def test_dropping_a_registered_cell_is_structural_not_fixable_by_repicking():
    episodes = [row for row in full_cohort(train=400, validation=120)
                if row['cell'] != CELLS[-1]]
    _train, _validation, _unused, problems = binder.select_rows(
        episodes, train_rows=32, validation_rows=10, required_cells=CELLS)
    assert any('dropped registered cells' in problem for problem in problems), problems


def make_run(tmp_path, *, episodes=None, gate='PASS', drift=False):
    run = tmp_path / 'cohort'
    (run / 'bundles').mkdir(parents=True, exist_ok=True)
    dataset = {'episodes': episodes if episodes is not None else full_cohort(),
               'all_attempts': 80, 'source': 'simulation_expert'}
    (run / 'dataset.json').write_text(json.dumps(dataset), encoding='utf-8')
    (run / 'gate.json').write_text(json.dumps({'verdict': gate}), encoding='utf-8')
    digest = hashlib.sha256((run / 'dataset.json').read_bytes()).hexdigest()
    (run / 'terminal.json').write_text(json.dumps(
        {'dataset_sha256': 'deadbeef' if drift else digest}), encoding='utf-8')
    return run


def test_bind_refuses_without_touching_the_bundle_stage(tmp_path, capsys):
    empty = tmp_path / 'nowhere'
    result = binder.bind(run_root=empty)
    assert result['status'] == 'NO_DATASET'
    assert not any(empty.iterdir()) if empty.exists() else True


def test_bind_refuses_a_failed_expert_gate(tmp_path):
    run = make_run(tmp_path, gate='TECHNICALLY_INADMISSIBLE')
    result = binder.bind(run_root=run)
    assert result['status'] == 'TECHNICALLY_INADMISSIBLE'
    assert 'expert gate' in result['problems'][0]
    assert not (run / 'M01_BIND_RECEIPT.json').exists()


def test_bind_refuses_manifest_drift(tmp_path):
    run = make_run(tmp_path, drift=True)
    result = binder.bind(run_root=run)
    assert result['status'] == 'TECHNICALLY_INADMISSIBLE'
    assert 'manifest drift' in result['problems'][0]


def test_bind_refuses_a_short_cohort_before_writing_anything(tmp_path):
    run = make_run(tmp_path, episodes=full_cohort(train=4, validation=4))
    result = binder.bind(run_root=run)
    assert result['status'] == protocol.METHOD_NOT_ADMITTED
    assert not (run / 'bundles' / 'bundle_paired.json').exists()
    assert not (run / 'M01_BIND_RECEIPT.json').exists(), 'a refused cohort writes no receipt'


def test_bind_into_config_moves_the_cohort_from_plan_to_bound():
    bound = {'status': 'BOUND', 'cohort': 'queue_m1', 'bundle': 'runs/x/bundle_paired.json',
             'bundle_sha256': 'a' * 64, 'pair_table': 'reports/x/PAIR_TABLE.json',
             'pair_table_sha256': 'b' * 64, 'train_ids': ['e1', 'e2'],
             'validation_ids': ['e3'], 'collected_but_unused': ['e4'],
             'collection_cost_receipt': {'seconds_per_accepted_attempt': 6.1}}
    cfg = binder.bind_into_config(protocol.build_config(), bound)
    assert cfg['data']['bundle_abs'] == bound['bundle']
    assert cfg['data']['bundle_sha256'] == bound['bundle_sha256']
    assert 'cohort_to_be_collected' not in cfg['data'], 'a bound cohort is no longer to-be-collected'
    assert cfg['data']['cohort_bound']['train_rows'] == 2
    with pytest.raises(ValueError, match='unbound'):
        binder.bind_into_config(protocol.build_config(), {'status': 'NO_DATASET', 'problems': []})


def test_pair_table_is_built_only_from_selected_rows(tmp_path):
    selected = [{'id': 'home_1', 'seed': 46000, 'cell': 'home', 'split': 'train',
                 'path': str(fake_npz(tmp_path, 'h', [[0.0, 0.0]] * 20))},
                {'id': 'shift_1', 'seed': 46000, 'cell': 'target_x_p020', 'split': 'train',
                 'path': str(fake_npz(tmp_path, 's', [[0.02, 0.0]] * 20))}]
    conditions = [{'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
                  {'id': 'target_x_p020', 'kind': 'target', 'delta': [0.02, 0.0]}]
    table = binder.build_pair_table_for(tmp_path, selected, conditions)
    assert table['pairs'], 'a real same-seed pair must produce chunks'
    assert {pair['perturbation_kind'] for pair in table['pairs']} == {'target_translation'}
    assert table['selection_scope']
    ids = {pair['home_row_id'] for pair in table['pairs']} | {pair['shifted_row_id']
                                                              for pair in table['pairs']}
    assert ids == {'home_1', 'shift_1'}, 'no row outside the frozen selection may enter the table'


def test_a_row_without_a_declared_split_is_refused_not_defaulted():
    """Guessing 'train' for a missing split would let held-out material into tau calibration."""
    with pytest.raises(KeyError):
        binder.build_pair_table_for(Path('.'), [
            {'id': 'a', 'seed': 46000, 'cell': 'home', 'path': 'x.npz'},
            {'id': 'b', 'seed': 46000, 'cell': 'target_x_p020', 'split': 'train', 'path': 'y.npz'}],
            [{'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
             {'id': 'target_x_p020', 'kind': 'target', 'delta': [0.02, 0.0]}])


def fake_npz(tmp_path, name, positions):
    import numpy as np
    path = tmp_path / f'{name}.npz'
    np.savez_compressed(path, action_xy=np.asarray(positions, dtype=float))
    return path
