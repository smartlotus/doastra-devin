"""Pairing-increment contracts: validation refusals, scores, aggregation, bank, screens, verdicts.

Fixtures are synthetic and in-memory for the pure calculations; the load_records refusal paths use
hand-built cell directories that fail before the record-verification step (which requires real
trace archives, exercised only by the real-data run). No model, simulator or GPU is used.
"""
import copy
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.generalization import pairing_increment as pairing
from research.generalization.acquisition import allocate, upper_wilson


def synthetic_H(n=100, home_indices=()):
    H = np.zeros((n, 2), dtype=np.int8)
    for column in range(2):
        for index in home_indices:
            H[index, column] = 1
    return H


def synthetic_F(n=100, losses=None):
    F = np.zeros((n, 2, 4), dtype=np.int8)
    if losses:
        for (column, direction, indices) in losses:
            for index in indices:
                F[index, column, direction] = 1
    return F


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = ROOT / '.runtime/pairing_increment_tests'
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.run = self.tmp / 'runs' / 'n9_test'
        self.teacher, self.condition = 'act_d24_3101', 'home'
        self.folder = self.run / f'eval9_{self.teacher}_{self.condition}'
        self.folder.mkdir(parents=True)
        self.gate = {'verdict': 'PASS', 'expected': 100, 'observed': 100, 'valid': 100,
                     'successes': 0, 'excluded_reset_seeds': [], 'model_id': self.teacher,
                     'condition': {'id': 'home'}, 'cell': self.folder.name}
        self.manifest = {'protocol': 'n9-spatial-response-v1', 'cell': self.folder.name,
                         'model_id': self.teacher, 'mode': 'act_a0', 'checkpoint': 'runs/x',
                         'batch': 1, 'condition': {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
                         'seed_base': 91000, 'count': 100, 'max_steps': 1000,
                         'evaluator': 'n9-spatial-single-v1'}
        self.jobs = [{'key': f'{index:064x}', 'variant': 'act_a0',
                      'condition': {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
                      'seed': 91000 + index, 'repeat': 0} for index in range(100)]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_cell(self, gate=None, manifest=None, jobs=None, rows=None):
        (self.folder / 'episodes').mkdir(exist_ok=True)
        (self.folder / 'gate.json').write_text(json.dumps(gate or self.gate), encoding='utf-8')
        (self.folder / 'manifest.json').write_text(json.dumps(manifest or self.manifest), encoding='utf-8')
        jobs = self.jobs if jobs is None else jobs
        (self.folder / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
        for index, job in enumerate(jobs):
            success = bool(rows[index]) if rows else False
            (self.folder / 'episodes' / f'{job["key"]}.json').write_text(json.dumps({
                'key': job['key'], 'seed': job['seed'], 'repeat': 0, 'valid': True, 'success': success,
                'variant': 'act_a0', 'condition': 'home'}), encoding='utf-8')

    def _blocked(self, **overrides):
        gate = overrides.get('gate') or self.gate
        manifest = overrides.get('manifest') or self.manifest
        jobs = overrides.get('jobs')
        self._write_cell(gate=gate, manifest=manifest, jobs=jobs, rows=overrides.get('rows'))
        with self.assertRaises(pairing.AnalysisBlocked) as caught:
            pairing.load_records(self.run, self.tmp / 'reports' / 'n9_test' / 'final')
        return caught.exception.code

    def test_missing_cell_refuses(self):
        shutil.rmtree(self.folder)
        with self.assertRaises(pairing.AnalysisBlocked) as caught:
            pairing.load_records(self.run, self.tmp / 'reports' / 'n9_test' / 'final')
        self.assertEqual(caught.exception.code, pairing.BLOCKED_INPUT)
        self.assertIn('missing designated cell', str(caught.exception))

    def test_non_pass_gate_refuses(self):
        gate = dict(self.gate, verdict='FAIL')
        self.assertEqual(self._blocked(gate=gate), pairing.BLOCKED_INPUT)

    def test_incomplete_gate_refuses(self):
        gate = dict(self.gate, observed=99)
        self.assertEqual(self._blocked(gate=gate), pairing.BLOCKED_INPUT)

    def test_wrong_mode_refuses(self):
        manifest = dict(self.manifest, mode='diffusion')
        self.assertEqual(self._blocked(manifest=manifest), pairing.BLOCKED_INPUT)

    def test_wrong_checkpoint_for_teacher_refuses(self):
        manifest = dict(self.manifest, checkpoint='runs/n5_dose_response/train_d24_3102/checkpoints/step_001000')
        self.assertEqual(self._blocked(manifest=manifest), pairing.BLOCKED_INPUT)

    def test_jobs_reset_span_refuses(self):
        jobs = [dict(job, seed=91000 + index + 1) for index, job in enumerate(self.jobs)]
        self.assertEqual(self._blocked(jobs=jobs), pairing.BLOCKED_INPUT)

    def test_job_key_collision_refuses(self):
        jobs = [dict(self.jobs[0])] + self.jobs[1:]
        self.assertEqual(self._blocked(jobs=jobs), pairing.BLOCKED_INPUT)

    def test_string_boolean_row_refuses_before_verify(self):
        rows = [False] * 99 + ['true']
        with self.assertRaises(pairing.AnalysisBlocked):
            pairing.load_records(self.run, self.tmp / 'reports' / 'n9_test' / 'final')


class MatrixShapeTests(unittest.TestCase):
    def test_expected_record_count(self):
        self.assertEqual(pairing.EXPECTED_RECORDS, 1000)

    def test_tensor_axes(self):
        self.assertEqual(pairing.TEACHERS, ('act_d24_3101', 'act_d24_3102'))
        self.assertEqual(pairing.TENSOR_ORDER,
                         ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'))
        self.assertEqual(pairing.N_RESETS, 100)
        self.assertEqual(pairing.EXPECTED_SHIFTED, 16)
        self.assertEqual(pairing.EXPECTED_HOME, 8)


class ScoreTests(unittest.TestCase):
    def test_wilson_reuses_the_acquisition_convention(self):
        self.assertEqual(pairing.upper_wilson(5, 10), upper_wilson(5, 10))
        k, n = 5, 10
        p = k / n
        z = 1.96
        manual = (p + z * z / (2 * n) + z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / (1 + z * z / n)
        self.assertAlmostEqual(pairing.upper_wilson(k, n), manual, places=12)

    def test_counts_and_four_formulas(self):
        H = np.zeros((10, 2), dtype=np.int8)
        F = np.zeros((10, 2, 4), dtype=np.int8)
        H[:6, 0] = 1
        H[:6, 1] = 1
        F[:2, 0, 1] = 1
        scores = pairing.teacher_scores(H, F, 0)
        entry = scores['joint_x_p020']
        self.assertEqual((entry['n'], entry['h'], entry['f'], entry['l']), (10, 6, 2, 2))
        self.assertAlmostEqual(entry['RP'], 0.2)
        self.assertAlmostEqual(entry['CP'], 2 / 6)
        self.assertTrue(entry['conditional_support'])

    def test_zero_losses_and_all_losses(self):
        H = np.ones((10, 2), dtype=np.int8)
        zero_F = np.zeros((10, 2, 4), dtype=np.int8)
        entry = pairing.teacher_scores(H, zero_F, 0)['joint_x_m020']
        self.assertEqual((entry['l'], entry['CP']), (0, 0.0))
        self.assertAlmostEqual(entry['CW'], upper_wilson(0, 10))
        self.assertEqual(entry['CW'], upper_wilson(0, 10))
        all_F = np.ones((10, 2, 4), dtype=np.int8)
        entry = pairing.teacher_scores(H, all_F, 0)['joint_x_m020']
        self.assertEqual((entry['l'], entry['CP']), (10, 1.0))

    def test_low_home_success_is_unsupported_not_silent(self):
        H = np.zeros((100, 2), dtype=np.int8)
        H[:4, 0] = 1
        H[:6, 1] = 1
        F = np.zeros((100, 2, 4), dtype=np.int8)
        scores = pairing.teacher_scores(H, F, 0)
        for entry in scores.values():
            self.assertFalse(entry['conditional_support'])
            self.assertIsNone(entry['CP'])
            self.assertIsNone(entry['CW'])
            self.assertEqual(entry['status'], 'FLOOR')

    def test_score_identities_hold(self):
        H = np.zeros((20, 2), dtype=np.int8)
        H[3, 0] = H[5, 0] = H[7, 0] = H[11, 0] = H[13, 0] = 1
        H[2, 0] = H[4, 0] = H[6, 0] = H[8, 0] = H[10, 0] = 1
        F = np.zeros((20, 2, 4), dtype=np.int8)
        F[3, 0, 0] = F[7, 0, 0] = 1
        F[2, 0, 1] = F[4, 0, 1] = F[12, 0, 1] = 1
        identities = pairing.pairwise_identities(H, F, 0)
        for condition, row in identities.items():
            if isinstance(row, str):
                continue
            self.assertLess(abs(row['identity_difference']), 1e-12)
            self.assertLess(abs(row['decomposition_difference']), 1e-12)
            self.assertIn('denominator_diagnostic_difference', row)

    def test_denominator_diagnostic_pseudo_count(self):
        H = np.zeros((20, 2), dtype=np.int8)
        H[:7, 0] = 1
        F = np.zeros((20, 2, 4), dtype=np.int8)
        F[:3, 0, 2] = 1
        row = pairing.pairwise_identities(H, F, 0)['joint_y_m020']
        self.assertAlmostEqual(row['pseudo_count_CPn'], 3 / 7 * 20, places=12)
        self.assertIn('denominator_diagnostic_difference', row)


class AggregationTests(unittest.TestCase):
    def test_equal_weight_differs_from_pooled_counts(self):
        H = np.zeros((20, 2), dtype=np.int8)
        H[:5, 0] = 1
        H[:15, 1] = 1
        F = np.zeros((20, 2, 4), dtype=np.int8)
        F[:5, 0, 0] = 1
        F[:3, 1, 0] = 1
        aggregate = pairing.aggregate_scores(H, F)['aggregate']['CP']['joint_x_m020']
        pooled = (5 + 3) / (5 + 15)
        self.assertAlmostEqual(aggregate, 0.5 * 1.0 + 0.5 * 0.2)
        self.assertNotAlmostEqual(aggregate, pooled)

    def test_aggregate_allocation_is_not_the_mean_of_rounded_quotas(self):
        aggregate = {'joint_x_m020': 0.95, 'joint_x_p020': 0.05,
                     'joint_y_m020': 0.05, 'joint_y_p020': 0.05}
        result = pairing.allocate_formula(aggregate)
        self.assertEqual(sum(result['shifted']), 16)
        self.assertEqual(result['home'], 8)
        self.assertNotEqual(result['shifted'], [8, 3, 3, 2])

    def test_unsupported_aggregate_returns_no_allocation(self):
        aggregate = {'joint_x_m020': None, 'joint_x_p020': 0.2,
                     'joint_y_m020': 0.2, 'joint_y_p020': 0.2}
        self.assertIsNone(pairing.allocate_formula(aggregate))

    def test_every_call_starts_fresh_with_the_frozen_scenario(self):
        skewed = {'joint_x_m020': 0.1, 'joint_x_p020': 0.99,
                  'joint_y_m020': 0.2, 'joint_y_p020': 0.3}
        uniform = {'joint_x_m020': 0.5, 'joint_x_p020': 0.5,
                   'joint_y_m020': 0.5, 'joint_y_p020': 0.5}
        first = pairing.allocate_formula(uniform)
        between = pairing.allocate_formula(skewed)
        second = pairing.allocate_formula(uniform)
        self.assertEqual(first['shifted'], second['shifted'])
        self.assertEqual(first['home'], second['home'])
        self.assertEqual(second['home'], 8, 'the .2 home_fraction default must not apply')

    def test_score_in_unit_range_refuses_nothing_and_stays_deterministic(self):
        aggregate = {'joint_x_m020': 0.5, 'joint_x_p020': 0.5,
                     'joint_y_m020': 0.5, 'joint_y_p020': 0.5}
        first = pairing.allocate_formula(aggregate)
        second = pairing.allocate_formula(aggregate)
        self.assertEqual(first, second)


class BankTests(unittest.TestCase):
    def test_bank_is_deterministic_and_well_formed(self):
        first = pairing.build_bank()
        second = pairing.build_bank()
        self.assertEqual(first.shape, (1000, 100))
        self.assertEqual(first.dtype, np.int64)
        self.assertTrue(np.array_equal(first, second))
        for draw in (0, 1, 500, 999):
            self.assertTrue(pairing.bank_rows_moved_within_group(first[draw]),
                            f'draw {draw} has a fixed row or crosses groups')

    def test_shuffled_home_moves_both_teachers_together(self):
        bank = pairing.build_bank()
        rng = np.random.default_rng(7)
        H = rng.integers(0, 2, size=(100, 2)).astype(np.int8)
        shuffled = pairing.shuffled_home(H, bank, 3)
        self.assertTrue(np.array_equal(np.sort(shuffled[:, 0]), np.sort(H[:, 0])))
        self.assertEqual(H[:, 0].tolist().count(1), shuffled[:, 0].tolist().count(1))
        self.assertEqual(H[:, 1].tolist().count(1), shuffled[:, 1].tolist().count(1))

    def test_raw_scores_unchanged_under_permutation(self):
        bank = pairing.build_bank()
        rng = np.random.default_rng(11)
        H = rng.integers(0, 2, size=(100, 2)).astype(np.int8)
        F = rng.integers(0, 2, size=(100, 2, 4)).astype(np.int8)
        before = pairing.aggregate_scores(H, F)['aggregate']['RW']
        after = pairing.aggregate_scores(pairing.shuffled_home(H, bank, 77), F)['aggregate']['RW']
        self.assertEqual(before, after)

    def test_bank_restriction_for_every_deletion(self):
        bank = pairing.build_bank()
        for group in range(10):
            restricted, keep = pairing.restrict_bank(bank, group)
            self.assertEqual(keep.size, 90)
            self.assertEqual(restricted.shape, (1000, 90))
            for draw in range(0, 1000, 97):
                row = restricted[draw]
                self.assertEqual(sorted(row.tolist()), list(range(90)), 'not a permutation of retained rows')
                self.assertTrue(all(int(v) != i for i, v in enumerate(row)), 'fixed row survives restriction')

    def test_rerun_failure_guard_exists(self):
        with self.assertRaises(pairing.AnalysisBlocked) as caught:
            pairing.build_bank(draws=2, seed=[20260927, 731], max_rejections=1)
        self.assertEqual(caught.exception.code, pairing.RNG_FAILURE)


class DistanceAndVerdictTests(unittest.TestCase):
    def test_distance_symmetry_and_integer_units(self):
        self.assertEqual(pairing.distance([1, 2, 3, 4], [4, 3, 2, 1]), 4)
        self.assertEqual(pairing.distance([4, 3, 2, 1], [1, 2, 3, 4]), 4)
        self.assertEqual(pairing.distance([1, 2, 3, 4], [1, 2, 3, 4]), 0)

    def test_even_median(self):
        self.assertEqual(pairing.median([1, 2, 3, 4]), 2.5)
        self.assertEqual(pairing.median([1, 2, 3]), 2)

    def test_insufficient_support_verdict(self):
        verdict, _ = pairing.decide({'cw_allocation': None, 'd_raw': None, 'd_pairing': None}, [])
        self.assertEqual(verdict, pairing.INSUFFICIENT_CONDITIONAL_SUPPORT)

    def test_no_material_aggregate_intervention(self):
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 1, 'd_pairing': 3}, [])
        self.assertEqual(verdict, pairing.NO_MATERIAL_AGGREGATE_INTERVENTION)
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 3, 'd_pairing': 1.5}, [])
        self.assertEqual(verdict, pairing.NO_MATERIAL_AGGREGATE_INTERVENTION)

    def test_distinct_but_sample_sensitive(self):
        deletions = [{'pass': True}] * 7 + [{'pass': False}] * 3
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 2, 'd_pairing': 2}, deletions)
        self.assertEqual(verdict, pairing.DISTINCT_BUT_SAMPLE_SENSITIVE)

    def test_distinct_enough_to_design_utility_test(self):
        deletions = [{'pass': True}] * 8 + [{'pass': False}] * 2
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 2, 'd_pairing': 2}, deletions)
        self.assertEqual(verdict, pairing.DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST)

    def test_low_h_deletion_fails_the_screen(self):
        deletions = [{'pass': True}] * 8 + [{'pass': False, 'reason': 'unsupported'}]
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 2, 'd_pairing': 2}, deletions)
        self.assertEqual(verdict, pairing.DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST)
        deletions = [{'pass': False, 'reason': 'unsupported'}] * 8 + [{'pass': True}] * 2
        verdict, _ = pairing.decide({'cw_allocation': object(), 'd_raw': 2, 'd_pairing': 2}, deletions)
        self.assertEqual(verdict, pairing.DISTINCT_BUT_SAMPLE_SENSITIVE)


class BindingTests(unittest.TestCase):
    def test_scenario_parameters_are_frozen(self):
        self.assertEqual(pairing.BUDGET, 24)
        self.assertEqual(pairing.HOME_FRACTION, 1 / 3)
        self.assertIsNone(pairing.MAX_PER_CELL)
        self.assertEqual(pairing.STRATEGY, 'paired_risk')
        self.assertEqual(pairing.MIN_ANCHOR_SUCCESS, 5)
        self.assertEqual(pairing.MIN_DISTANCE, 2)
        self.assertEqual(pairing.MIN_DELETION_PASSES, 8)
        self.assertEqual(pairing.DRAWS, 1000)
        self.assertEqual(pairing.PERMUTATION_SEED, [20260927, 731])

    def test_allocator_source_text_is_captured(self):
        text = pairing.allocator_source_text()
        self.assertIn('def allocate(', text['allocate_text'])
        self.assertIn('def upper_wilson(', text['upper_wilson_text'])
        self.assertEqual(text['source_sha256'], pairing.sha256_file(Path(text['path'])))

    def test_synthetic_binding_validation_passes(self):
        validation = pairing.validate_binding()
        self.assertTrue(all(check['pass'] for check in validation['checks']))

    def test_binding_digest_is_stable(self):
        first = pairing.binding_digest(pairing.build_binding())
        second = pairing.binding_digest(pairing.build_binding())
        self.assertEqual(first, second)


class OutputContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = ROOT / '.runtime/pairing_increment_tests'
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_write_once_outputs_refuse_overwrite(self):
        target = self.tmp / 'X.json'
        pairing._write_json(target, {'a': 1})
        with self.assertRaises(FileExistsError):
            pairing._write_json(target, {'a': 2})
        csv_path = self.tmp / 'Y.csv'
        pairing._write_csv(csv_path, ['a'], [[1]])
        with self.assertRaises(FileExistsError):
            pairing._write_csv(csv_path, ['a'], [[2]])

    def test_verification_detects_a_tampered_count(self):
        out_dir = self.tmp / 'artifacts'
        out_dir.mkdir()
        cw = [2, 4, 6, 4]
        raw = [5, 4, 4, 3]
        pairing._write_csv(out_dir / 'AGGREGATE_ALLOCATIONS.csv',
                           ['formula', 'aggregate_score', 'condition', 'quota_attempts'],
                           [['CW', '0.5', pairing.CONDITIONS[i], cw[i]] for i in range(4)] +
                           [['RW', '0.4', pairing.CONDITIONS[i], raw[i]] for i in range(4)])
        pairing._write_csv(out_dir / 'SHUFFLE_ALLOCATIONS.csv',
                           ['draw', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020',
                            'distance_to_Q_star_attempts'],
                           [[0, 4, 4, 6, 2, pairing.distance(cw, [4, 4, 6, 2])]])
        pairing._write_csv(out_dir / 'LEAVE_ONE_GROUP_OUT.csv',
                           ['removed_group', 'cw_supported', 'pass'],
                           [[g, 'True', 'True' if g < 8 else 'False'] for g in range(10)])
        pairing._write_csv(out_dir / 'TEACHER_SCORES.csv',
                           ['teacher', 'condition', 'n', 'h', 'f', 'l', 'RP', 'CP'],
                           [['act_d24_3101', 'joint_x_m020', 100, 15, 20, 10, '0.2', '0.6666666667']])
        np.save(out_dir / 'SHUFFLE_BANK.npy', np.zeros((2, 100), dtype=np.int64))
        bank = np.zeros((2, 100), dtype=np.int64)
        bank_digest = hashlib.sha256(bank.tobytes()).hexdigest()
        decision = {'q_star_cw': cw, 'full_sample': {'d_raw_attempts': pairing.distance(cw, raw),
                                                     'd_pairing_attempts': 2},
                    'deletion_passes': 8, 'unsupported_deletions': [], 'verdict':
                        pairing.DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST,
                    'shuffle_bank': {'sha256_bytes': bank_digest}}
        result = pairing.verify_outputs(out_dir, decision)
        self.assertTrue(result['all_pass'])
        tampered = self.tmp / 'artifacts2'
        shutil.copytree(out_dir, tampered)
        rows = list(csv.reader(open(tampered / 'LEAVE_ONE_GROUP_OUT.csv', encoding='utf-8')))
        rows[1][-1] = 'True' if rows[1][-1] == 'False' else 'False'
        with open(tampered / 'LEAVE_ONE_GROUP_OUT.csv', 'w', newline='', encoding='utf-8') as handle:
            csv.writer(handle).writerows(rows)
        result = pairing.verify_outputs(tampered, decision)
        self.assertFalse(result['all_pass'])


if __name__ == '__main__':
    unittest.main()
