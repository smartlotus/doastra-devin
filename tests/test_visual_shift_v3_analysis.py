"""SYNTHETIC tests for the V3 offline analysis adapter (L1-PUSHT-V3-CLOSE step 2b).

Every fixture here is fabricated. Nothing in this file reads or writes a real run directory, launches
a job, or touches a device. The point is to prove the adapter refuses structurally bad input and that
the macro-averaged endpoint, not a pooled rate, is what decides — a test suite that only ever saw the
one real dataset could not show either.

`spatial.workflow.load_record` is monkeypatched in the reconciliation tests so the adapter's
count/gate/identity logic can be exercised without manufacturing 100 geometrically valid trajectories;
those tests therefore verify reconciliation, not trajectory integrity (which the real run exercised).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

spec = importlib.util.spec_from_file_location('v3_analysis',
                                              ROOT / 'scripts/l1_visual_shift_v3_analysis.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

from research.generalization import visual_shift_analysis as analysis  # noqa: E402

SEEDS = [4407, 4408, 4409]
CONDITIONS = ['home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
SHIFTED = CONDITIONS[1:]


def synthetic_records(c_rates, t_rates, home_c=0.30, home_t=0.40, per_cell=100, arms=('C', 'T')):
    """Deterministic fabricate: one rate per condition, replicated per seed pair."""
    rows = []
    for seed in SEEDS:
        for index, condition in enumerate(CONDITIONS):
            for arm in arms:
                if arm not in ('C', 'T'):
                    continue
                rate = ((home_c if arm == 'C' else home_t) if condition == 'home'
                        else (c_rates[index - 1] if arm == 'C' else t_rates[index - 1]))
                successes = round(rate * per_cell)
                for reset in range(per_cell):
                    rows.append({'condition': condition, 'arm': arm, 'optimizer_seed': seed,
                                 'seed_pair': SEEDS.index(seed) + 1, 'reset_seed': 150600 + 100 * seed,
                                 'valid': True, 'success': reset < successes,
                                 'initial_success': False, 'steps': 100, 'wall_s': 6.0,
                                 'cell': f'{arm}/{seed}/{condition}', 'checkpoint_hash': 'x',
                                 'processor_hash': 'y', 'postprocessor_hash': 'z',
                                 'final_dxy': 0.01, 'final_yaw_error_deg': 1.0})
    return rows


# --- structural refusals ---------------------------------------------------------------------------
def test_refuses_a_directory_without_a_freeze(tmp_path):
    with pytest.raises(adapter.AnalysisRefused, match='FREEZE.json'):
        adapter.resolve_run(tmp_path)


def test_refuses_a_run_directory_that_disagrees_with_its_frozen_digest(tmp_path):
    run = tmp_path / 'l1_visual_shift_wrongname'
    run.mkdir()
    (run / 'FREEZE.json').write_text(json.dumps(
        {'protocol_digest': 'a' * 64, 'training_jobs': 6, 'evaluation_cells': 30}), encoding='utf-8')
    with pytest.raises(adapter.AnalysisRefused, match='does not match the frozen digest'):
        adapter.resolve_run(run)


def test_missing_cell_refuses_the_whole_analysis():
    """One absent condition must stop the analysis, never be averaged over or filled in."""
    records = synthetic_records([0.20] * 4, [0.25] * 4)
    without_one = [r for r in records if not (r['arm'] == 'T' and r['optimizer_seed'] == 4409
                                              and r['condition'] == 'joint_y_p020')]
    assert len(without_one) < len(records)
    with pytest.raises(ValueError, match='has no valid cell'):
        analysis.paired_effects(without_one, SEEDS)


def test_empty_cell_is_not_silently_read_as_zero():
    records = synthetic_records([0.20] * 4, [0.25] * 4)
    stripped = [dict(r, valid=False) for r in records
                if r['condition'] == 'joint_x_m020' and r['arm'] == 'C' and r['optimizer_seed'] == 4407]
    mixed = [r for r in records if not (r['condition'] == 'joint_x_m020' and r['arm'] == 'C'
                                        and r['optimizer_seed'] == 4407)] + stripped
    with pytest.raises(ValueError, match='no valid cell'):
        analysis.paired_effects(mixed, SEEDS)


def test_populated_output_directory_is_refused(tmp_path):
    target = tmp_path / 'final_analysis'
    target.mkdir()
    (target / 'sentinel.txt').write_text('existing artifact', encoding='utf-8')
    with pytest.raises(adapter.AnalysisRefused, match='is populated'):
        adapter.prepare_output_dir(target)


def test_empty_output_directory_is_created(tmp_path):
    target = tmp_path / 'fresh'
    assert adapter.prepare_output_dir(target) == target and target.is_dir()


# --- count, gate and identity reconciliation --------------------------------------------------------
def _fake_cell_tree(root, *, gate_overrides=None, digest='ab' * 32, cells=None, jobs=None):
    """Build a minimal run tree the adapter can walk with a patched load_record."""
    run = root / 'l1_visual_shift_abababababab'
    (run / 'manifests').mkdir(parents=True)
    freeze = {'protocol_digest': digest, 'training_jobs': 6, 'evaluation_cells': 30,
              'schema': 'l1-visual-shift-freeze-summary-v3'}
    (run / 'FREEZE.json').write_text(json.dumps(freeze), encoding='utf-8')
    cell_list = cells if cells is not None else [
        {'id': f'C/{seed}/{condition}', 'arm': 'C', 'condition': condition, 'optimizer_seed': seed,
         'seed_pair': index + 1, 'count': 4, 'seed_base': 150600 + 100 * index, 'max_steps': 1000,
         'checkpoint': f'{run.name}/train_c_seed{seed}/checkpoints/step_005000',
         'run': f'{run.name}/eval_c_seed{seed}_{condition}'}
        for index, seed in enumerate(SEEDS) for condition in CONDITIONS]
    (run / 'manifests' / 'EVALUATION_CELLS.json').write_text(json.dumps(cell_list), encoding='utf-8')
    for cell in cell_list:
        cell_dir = run / Path(cell['run']).name
        (cell_dir / 'episodes').mkdir(parents=True, exist_ok=True)
        job_rows = jobs if jobs is not None else [
            {'seed': cell['seed_base'] + offset, 'arm': cell['arm'],
             'condition': {'id': cell['condition'], 'kind': 'home' if cell['condition'] == 'home'
                           else 'joint', 'delta': [0.0, 0.0]},
             'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
             'key': hashlib.sha256(f'{cell["id"]}-{offset}'.encode()).hexdigest(),
             'checkpoint_hash': 'h', 'processor_hash': 'p',
             'postprocessor_hash': 'q'} for offset in range(cell['count'])]
        (cell_dir / 'jobs.json').write_text(json.dumps(job_rows), encoding='utf-8')
        for job in job_rows:
            (cell_dir / 'episodes' / f"{job['key']}.json").write_text(json.dumps(
                {'valid': True, 'success': False, 'initial_success': False, 'steps': 10,
                 'final_dxy': 0.02, 'final_yaw_error_deg': 2.0}), encoding='utf-8')
        gate = {'verdict': 'PASS', 'cell': cell['id'], 'arm': cell['arm'],
                'condition': cell['condition'], 'checkpoint': cell['checkpoint'],
                'protocol_digest': digest, 'observed': len(job_rows), 'expected': cell['count'],
                'valid': len(job_rows), 'successes': 0, 'errors': [], 'unexpected': [],
                'jobs_hash': None}
        gate.update(gate_overrides or {})
        (cell_dir / 'gate.json').write_text(json.dumps(gate), encoding='utf-8')
    return run


def test_gate_count_mismatch_is_reported_not_absorbed(tmp_path, monkeypatch):
    from spatial import workflow
    monkeypatch.setattr(workflow, 'load_record',
                        lambda run, job: {'valid': True, 'success': False, 'initial_success': False,
                                          'steps': 10, 'wall_s': 1.0, 'final_dxy': 0.02,
                                          'final_yaw_error_deg': 2.0})
    run = _fake_cell_tree(tmp_path, gate_overrides={'observed': 7})
    _records, rows, failures = adapter.verify_cells(run, json.loads(
        (run / 'manifests' / 'EVALUATION_CELLS.json').read_text(encoding='utf-8')), 'ab' * 32,
        base=tmp_path)
    assert any('recomputed observed' in text for text in failures)


def test_foreign_protocol_digest_is_reported(tmp_path, monkeypatch):
    from spatial import workflow
    monkeypatch.setattr(workflow, 'load_record',
                        lambda run, job: {'valid': True, 'success': False, 'initial_success': False,
                                          'steps': 10, 'wall_s': 1.0, 'final_dxy': 0.02,
                                          'final_yaw_error_deg': 2.0})
    digest = 'ab' * 32
    run = _fake_cell_tree(tmp_path, gate_overrides={'protocol_digest': 'cd' * 32})
    _rows, cells_rows, failures = adapter.verify_cells(run, json.loads(
        (run / 'manifests' / 'EVALUATION_CELLS.json').read_text(encoding='utf-8')), digest, base=tmp_path)
    assert any('gate digest' in text for text in failures)
    assert all(not row.get('protocol_digest_matches_freeze') for row in cells_rows)


def test_jobs_hash_mismatch_is_reported(tmp_path, monkeypatch):
    from spatial import workflow
    monkeypatch.setattr(workflow, 'load_record',
                        lambda run, job: {'valid': True, 'success': False, 'initial_success': False,
                                          'steps': 10, 'wall_s': 1.0, 'final_dxy': 0.02,
                                          'final_yaw_error_deg': 2.0})
    run = _fake_cell_tree(tmp_path, gate_overrides={'jobs_hash': 'deadbeef'})
    _rows, _cells_rows, failures = adapter.verify_cells(run, json.loads(
        (run / 'manifests' / 'EVALUATION_CELLS.json').read_text(encoding='utf-8')), 'ab' * 32,
        base=tmp_path)
    assert any('jobs_hash' in text for text in failures)


# --- known-threshold behaviour ----------------------------------------------------------------------
def test_known_below_threshold_fixture_yields_the_retire_verdict():
    """A synthetic +5 pp shortfall must produce the frozen NOT_WORTH verdict, not a pass."""
    records = synthetic_records([0.20, 0.20, 0.20, 0.20], [0.22, 0.22, 0.22, 0.22])
    result = analysis.analyse(records, SEEDS, {'models_complete': 6, 'models_expected': 6,
                                               'cells_pass': 30, 'cells_expected': 30}, True)
    assert result['screen_results']['mean_dG'] is False
    assert result['verdict'] == 'NOT_WORTH_REPLICATION_AT_THIS_BUDGET'


def test_known_above_threshold_fixture_yields_the_signal_verdict():
    records = synthetic_records([0.20] * 4, [0.30] * 4)
    result = analysis.analyse(records, SEEDS, {'models_complete': 6, 'models_expected': 6,
                                               'cells_pass': 30, 'cells_expected': 30}, True)
    assert result['verdict'] == 'PROMISING_CONDITIONAL_SIGNAL'


def test_home_tradeoff_is_a_distinct_verdict_not_a_pass():
    records = synthetic_records([0.20] * 4, [0.30] * 4, home_c=0.50, home_t=0.20)
    result = analysis.analyse(records, SEEDS, {'models_complete': 6, 'models_expected': 6,
                                               'cells_pass': 30, 'cells_expected': 30}, True)
    assert result['verdict'] == 'OBSERVED_TRADEOFF'


def test_incomplete_matrix_overrides_an_effect_pass():
    records = synthetic_records([0.20] * 4, [0.30] * 4)
    result = analysis.analyse(records, SEEDS, {'models_complete': 5, 'models_expected': 6,
                                               'cells_pass': 25, 'cells_expected': 30}, True)
    assert result['verdict'] == 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE'


def test_spent_budget_overrides_an_effect_pass():
    records = synthetic_records([0.20] * 4, [0.30] * 4)
    result = analysis.analyse(records, SEEDS, {'models_complete': 6, 'models_expected': 6,
                                               'cells_pass': 30, 'cells_expected': 30}, False)
    assert result['verdict'] == 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE'


# --- aggregation: macro decides, pooled never does ---------------------------------------------------
def test_macro_and_pooled_disagree_on_synthetic_skewed_data():
    """Macro weights the four shifted conditions and the seed pairs equally; pooled weights by cells.

    Here one seed pair carries almost all the eligible rollouts and shows a tiny gain, while two
    thin-cell seed pairs show large gains. Macro and pooled therefore separate sharply, which is the
    reason the frozen endpoint is the macro quantity and the pooled rate may only be shown.
    """
    # seed -> (eligible per cell, C successes, T successes) for the four shifted conditions
    shifted_design = {4407: (900, 180, 189), 4408: (10, 2, 6), 4409: (10, 2, 6)}
    rows = []
    for seed in SEEDS:
        eligible, c_hits, t_hits = shifted_design[seed]
        for condition in CONDITIONS:
            for arm in ('C', 'T'):
                if condition == 'home':
                    count, hits = eligible, round(0.50 * eligible)   # identical for both arms
                else:
                    count = eligible
                    hits = c_hits if arm == 'C' else t_hits
                for reset in range(count):
                    rows.append({'condition': condition, 'arm': arm, 'optimizer_seed': seed,
                                 'seed_pair': SEEDS.index(seed) + 1, 'reset_seed': reset,
                                 'valid': True, 'success': reset < hits,
                                 'initial_success': False, 'steps': 5, 'wall_s': 1.0,
                                 'cell': 'x', 'checkpoint_hash': 'h', 'processor_hash': 'p',
                                 'postprocessor_hash': 'q', 'final_dxy': 0.01,
                                 'final_yaw_error_deg': 1.0})
    effects = analysis.paired_effects(rows, SEEDS)
    macro = adapter.macro_and_pooled(effects, SEEDS)
    pooled = adapter.pooled_contrast(rows)
    assert pooled['warning'].startswith('pooled over rollout rows')
    assert macro['mean_dG'] > 0.20, macro
    assert pooled['pooled_endpoint_minus_control'] < 0.10, pooled
    assert abs(pooled['pooled_endpoint_minus_control'] - macro['mean_dG']) > 0.10
    # the decision path is driven by macro: mean of the three per-seed effects
    manual = sum(effects['dG'][s] for s in SEEDS) / 3
    assert abs(manual - macro['mean_dG']) < 1e-12


def test_pooled_rate_uses_eligible_only_and_reports_its_own_denominators():
    records = synthetic_records([0.20] * 4, [0.25] * 4)
    pooled = adapter.pooled_contrast(records)
    for arm in ('C', 'T'):
        assert pooled[arm]['eligible'] == pooled[arm]['attempted']
        assert pooled[arm]['pooled_rate'] == pooled[arm]['successes'] / pooled[arm]['eligible']


def test_pooled_endpoint_contrast_is_blind_to_the_home_cells():
    """A pooled stand-in for the macro endpoint must cover the cells the endpoint actually covers.

    Regression: the first version filtered by arm only, so the home cells leaked into a field named
    after the shifted endpoint, and the reported macro-versus-pooled gap was mostly home inclusion
    rather than aggregation. Home is made deliberately extreme here; the endpoint figure must not
    move, and the separately reported whole-matrix figure must.
    """
    baseline = adapter.pooled_contrast(synthetic_records([0.20] * 4, [0.30] * 4))
    skewed = adapter.pooled_contrast(synthetic_records([0.20] * 4, [0.30] * 4,
                                                       home_c=0.99, home_t=0.01))
    assert baseline['conditions_pooled'] == list(adapter.SHIFTED)
    assert 'home' not in baseline['conditions_pooled']
    assert abs(baseline['pooled_endpoint_minus_control']
               - skewed['pooled_endpoint_minus_control']) < 1e-12
    assert abs(baseline['whole_matrix_including_home']['pooled_minus_control']
               - skewed['whole_matrix_including_home']['pooled_minus_control']) > 0.10


def test_pairing_audit_detects_asymmetric_eligibility():
    records = synthetic_records([0.20] * 4, [0.25] * 4)
    clean, mismatch = adapter.pairing_audit(records)
    assert mismatch == 0 and len(clean) == 15
    poisoned = [dict(r, valid=False) for r in records
                if r['arm'] == 'T' and r['condition'] == 'home' and r['reset_seed'] == 150600 + 100 * 4407]
    keep = [r for r in records if not (r['arm'] == 'T' and r['condition'] == 'home'
                                        and r['reset_seed'] == 150600 + 100 * 4407)]
    _rows, mismatch = adapter.pairing_audit(keep + poisoned)
    assert mismatch == 1


def test_full_condition_table_carries_denominators_for_every_cell():
    records = synthetic_records([0.20] * 4, [0.25] * 4)
    table = adapter.full_condition_table(records, SEEDS)
    assert len(table) == 3 * 5 * 2
    assert all(row['eligible'] > 0 and row['attempted'] == 100 for row in table)
    shifted = [row for row in table if row['endpoint'] == 'shifted']
    assert len(shifted) == 3 * 4 * 2
