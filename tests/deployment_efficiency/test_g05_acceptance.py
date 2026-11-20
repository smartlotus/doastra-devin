"""CPU tests for the G05 acceptance layer: rates, coverage, leakage and gates.

The gate thresholds are read from a frozen fixture document, never hard-coded in
the analyzer, so these tests also pin that property: changing the fixture must
change the verdict.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_report as report_mod  # noqa: E402

PROTOCOL_FIXTURE = {
    'protocol_id': 'G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1',
    'objective': {'mode': 'PARAMETER_COMPRESSION'},
    'admission': {
        'gates': {
            'quality': {'home_min': 0.75, 'shifted_macro_min': 0.65,
                        'min_condition_min': 0.50,
                        'teacher_home_loss_max_pp': 5.0,
                        'teacher_shifted_macro_loss_max_pp': 5.0},
            'size': {'parameter_count_max': 60_000_000,
                     'weights_bytes_max': 256 * 1024 * 1024,
                     'latency_p95_ms_max': 50.0,
                     'peak_vram_bytes_max': 1024 ** 3},
            'integrity': {'coverage_complete': True, 'source_hashes_valid': True,
                          'teacher_frozen': True, 'evaluation_leakage': False,
                          'require_source_closure_clean': True},
        },
        'pre_registered_decisions': {
            'both_light_both_below_quality': 'improve the information contract',
            'distilled_better_but_below_absolute_gate': 'DEV_RESULT_NOT_PRODUCT_QUALIFIED',
        },
    },
}

MODELS = ('teacher_ddpm100', 'BC_ONLY_seed5101', 'BC_ONLY_seed5102',
          'DISTILLED_seed5101', 'DISTILLED_seed5102')
RESETS = 25


def units_fixture(models=MODELS, resets=RESETS):
    units = []
    for model in models:
        for condition in report_mod.CONDITIONS:
            for offset in range(resets):
                units.append({'unit_id': f'{model}|{condition}|{offset}',
                              'model_id': model, 'condition': condition,
                              'reset_seed': 5000 + offset,
                              'inference_seed': 1000000 + 5000 + offset,
                              'serving_variant': 'compact_student'})
    return units


def bodies_fixture(units, per_model):
    """``per_model`` maps model id to {'home': k, other conditions: rate}."""
    bodies = []
    for unit in units:
        spec = per_model[unit['model_id']]
        if unit['condition'] == 'home':
            successes = spec['home']
        else:
            successes = int(round(spec['shifted'] * RESETS))
            successes = min(RESETS, max(0, successes))
        index = unit['reset_seed'] - 5000
        bodies.append({'kind': 'quality', 'unit_id': unit['unit_id'],
                       'model_id': unit['model_id'], 'condition': unit['condition'],
                       'reset_seed': unit['reset_seed'],
                       'inference_seed': unit['inference_seed'],
                       'success': index < successes, 'valid': True,
                       'steps': 100, 'wall_s': 3.0})
    return bodies


def candidate_payload(home, shifted, worst, *, parameters=32_000_000,
                      latency_p95=18.0, vram=400 * 1024 ** 2):
    return {'home_rate': home, 'shifted_macro_rate': shifted,
            'min_condition_rate': worst,
            'latency_ms': {'p95': latency_p95},
            'size': {'parameter_count': parameters, 'weight_bytes': parameters * 4,
                     'peak_vram_bytes': vram}}


class RateTests(unittest.TestCase):
    def test_rates_weight_conditions_equally(self):
        units = units_fixture()
        bodies = bodies_fixture(units, {model: {'home': 20, 'shifted': 0.7}
                                        for model in MODELS})
        rates = report_mod.rates_by_model(bodies)
        entry = rates['BC_ONLY_seed5101']
        # 0.7 of 25 resets is not an integer count; the fixture truncates like the
        # simulator does, and the macro is the equal-weight mean of the four cells
        successes = int(round(0.7 * RESETS))
        expected_macro = sum(min(RESETS, max(0, successes)) / RESETS
                             for _ in report_mod.SHIFTED) / len(report_mod.SHIFTED)
        self.assertAlmostEqual(entry['home_rate'], 20 / 25, places=9)
        self.assertAlmostEqual(entry['shifted_macro_rate'], expected_macro, places=9)
        self.assertAlmostEqual(entry['min_condition_rate'], expected_macro, places=9)
        self.assertEqual(entry['episodes'], 125)

    def test_worst_condition_is_not_hidden_by_the_macro(self):
        units = units_fixture(resets=25)
        bodies = []
        for unit in units:
            success = True
            if unit['condition'] == 'joint_x_p020':
                success = (unit['reset_seed'] - 5000) < 2
            bodies.append({'kind': 'quality', 'unit_id': unit['unit_id'],
                           'model_id': unit['model_id'], 'condition': unit['condition'],
                           'reset_seed': unit['reset_seed'],
                           'inference_seed': unit['inference_seed'],
                           'success': success, 'valid': True})
        rates = report_mod.rates_by_model(bodies)
        self.assertAlmostEqual(rates['teacher_ddpm100']['min_condition_rate'], 2 / 25)
        self.assertAlmostEqual(rates['teacher_ddpm100']['home_rate'], 1.0)

    def test_invalid_initial_successes_are_excluded(self):
        units = units_fixture(models=('teacher_ddpm100',))
        bodies = [{'kind': 'quality', 'unit_id': units[0]['unit_id'],
                   'model_id': 'teacher_ddpm100', 'condition': 'home',
                   'reset_seed': units[0]['reset_seed'], 'inference_seed': 1,
                   'success': True, 'valid': False}]
        rates = report_mod.rates_by_model(bodies)
        entry = rates['teacher_ddpm100']['per_condition']['home']
        self.assertEqual(entry['n'], 0)
        self.assertIsNone(entry['rate'])


class CoverageAndLeakageTests(unittest.TestCase):
    def setUp(self):
        self.units = units_fixture()
        self.bodies = bodies_fixture(self.units, {model: {'home': 20, 'shifted': 0.7}
                                                  for model in MODELS})

    def test_complete_round_is_complete(self):
        coverage = report_mod.coverage_report(self.bodies, self.units)
        self.assertTrue(coverage['coverage_complete'])
        self.assertEqual(coverage['observed_units'], 625)

    def test_missing_unit_is_named(self):
        bodies = self.bodies[:-1]
        coverage = report_mod.coverage_report(bodies, self.units)
        self.assertFalse(coverage['coverage_complete'])
        self.assertEqual(len(coverage['missing_units']), 1)

    def test_unexpected_unit_is_not_silently_accepted(self):
        bodies = self.bodies + [dict(self.bodies[0], unit_id='trespasser')]
        coverage = report_mod.coverage_report(bodies, self.units)
        self.assertIn('trespasser', coverage['unexpected_units'])

    def test_leakage_detects_a_swapped_reset(self):
        bodies = [dict(self.bodies[0], reset_seed=999999)]
        leakage = report_mod.leakage_report(bodies, self.units)
        self.assertTrue(leakage['evaluation_leakage'])

    def test_no_leakage_on_an_honest_round(self):
        leakage = report_mod.leakage_report(self.bodies, self.units)
        self.assertFalse(leakage['evaluation_leakage'])


class GateTests(unittest.TestCase):
    def report_fixture(self, candidates, teacher_home=0.76, teacher_shifted=0.68,
                       coverage_complete=True, source_valid=True, leakage=False):
        return {
            'integrity': {'coverage_complete': coverage_complete,
                          'source_hashes_valid': source_valid,
                          'teacher_frozen': True,
                          'evaluation_leakage': leakage},
            'teacher': {'model_id': 'teacher_ddpm100', 'home_rate': teacher_home,
                        'shifted_macro_rate': teacher_shifted,
                        'min_condition_rate': 0.64},
            'candidates': candidates,
        }

    def test_pass_when_every_gate_is_met(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.80, 0.68, 0.56)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_PASS')
        self.assertEqual(result['selected_candidate'], 'BC_ONLY_seed5101')

    def test_miss_when_quality_is_short(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.72, 0.68, 0.56)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_MISS')
        self.assertFalse(result['candidates']['BC_ONLY_seed5101']['checks']['home_rate'])

    def test_miss_when_the_teacher_advantage_exceeds_the_margin(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.75, 0.60, 0.56)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        checks = result['candidates']['BC_ONLY_seed5101']['checks']
        self.assertFalse(checks['teacher_shifted_macro_loss_within_pp'])
        self.assertAlmostEqual(checks['teacher_shifted_macro_loss_pp'],
                               (0.68 - 0.60) * 100.0, places=6)

    def test_miss_when_only_lightweight_is_met(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.60, 0.50, 0.30)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        checks = result['candidates']['BC_ONLY_seed5101']['checks']
        self.assertTrue(checks['parameter_count'])
        self.assertTrue(checks['latency_p95_ms'])
        self.assertFalse(checks['shifted_macro_rate'])

    def test_miss_when_only_quality_is_met(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(
            0.80, 0.68, 0.56, parameters=90_000_000, latency_p95=180.0,
            vram=2 * 1024 ** 3)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        checks = result['candidates']['BC_ONLY_seed5101']['checks']
        self.assertFalse(checks['parameter_count'])
        self.assertFalse(checks['latency_p95_ms'])
        self.assertFalse(checks['peak_vram_bytes'])
        self.assertFalse(result['candidates']['BC_ONLY_seed5101']['passed'])

    def test_missing_latency_cannot_pass(self):
        payload = candidate_payload(0.80, 0.68, 0.56)
        payload['latency_ms'] = {}
        report = self.report_fixture({'BC_ONLY_seed5101': payload})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_MISS')
        self.assertFalse(result['candidates']['BC_ONLY_seed5101']['checks']['latency_p95_ms'])

    def test_missing_rate_cannot_pass(self):
        payload = candidate_payload(0.80, None, 0.56)
        report = self.report_fixture({'BC_ONLY_seed5101': payload})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_MISS')
        self.assertFalse(
            result['candidates']['BC_ONLY_seed5101']['checks']['has_all_three_rates'])

    def test_incomplete_coverage_blocks_instead_of_passing(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.80, 0.68, 0.56)},
                                     coverage_complete=False)
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_ADMISSION_BLOCKED')
        self.assertIn('coverage incomplete', result['blocking'])

    def test_source_drift_blocks(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.80, 0.68, 0.56)},
                                     source_valid=False)
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_ADMISSION_BLOCKED')
        self.assertIn('source closure drift', result['blocking'])

    def test_leakage_blocks(self):
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.80, 0.68, 0.56)},
                                     leakage=True)
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_ADMISSION_BLOCKED')

    def test_two_qualifying_candidates_are_both_reported(self):
        report = self.report_fixture({
            'BC_ONLY_seed5101': candidate_payload(0.80, 0.70, 0.58),
            'DISTILLED_seed5101': candidate_payload(0.78, 0.68, 0.60)})
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_PASS')
        self.assertEqual(sorted(result['qualifying_candidates']),
                         ['BC_ONLY_seed5101', 'DISTILLED_seed5101'])
        # deterministic tie-break: highest shifted macro, then worst condition, then name
        self.assertEqual(result['selected_candidate'], 'BC_ONLY_seed5101')

    def test_thresholds_come_from_the_protocol_not_the_code(self):
        strict = copy.deepcopy(PROTOCOL_FIXTURE)
        strict['admission']['gates']['quality']['home_min'] = 0.9
        report = self.report_fixture({'BC_ONLY_seed5101': candidate_payload(0.80, 0.68, 0.56)})
        self.assertEqual(report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)['verdict'],
                         'G05_DEV_GATE_PASS')
        self.assertEqual(report_mod.evaluate_acceptance(strict, report)['verdict'],
                         'G05_DEV_GATE_MISS')

    def test_relaxed_margin_flips_the_verdict(self):
        """A candidate that clears the absolute gates but not the teacher margin."""
        payload = candidate_payload(0.75, 0.66, 0.56)
        strict_teacher = {'home_rate': 0.90, 'shifted_macro_rate': 0.90}
        relaxed = copy.deepcopy(PROTOCOL_FIXTURE)
        relaxed['admission']['gates']['quality']['teacher_home_loss_max_pp'] = 30.0
        relaxed['admission']['gates']['quality']['teacher_shifted_macro_loss_max_pp'] = 30.0
        report = self.report_fixture({'BC_ONLY_seed5101': payload},
                                     teacher_home=strict_teacher['home_rate'],
                                     teacher_shifted=strict_teacher['shifted_macro_rate'])
        self.assertEqual(report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)['verdict'],
                         'G05_DEV_GATE_MISS')
        self.assertEqual(report_mod.evaluate_acceptance(relaxed, report)['verdict'],
                         'G05_DEV_GATE_PASS')


class ReportAssemblyTests(unittest.TestCase):
    def test_report_requires_the_paired_teacher(self):
        units = units_fixture(models=('BC_ONLY_seed5101',))
        bodies = bodies_fixture(units, {'BC_ONLY_seed5101': {'home': 20, 'shifted': 0.7}})
        with self.assertRaises(ValueError):
            report_mod.build_report(PROTOCOL_FIXTURE, bodies=bodies, expected_units=units,
                                    latency_by_model={}, size_by_model={},
                                    source_drift=[], teacher_drift=[],
                                    generated_utc='now', run_identity={})

    def test_report_lists_every_registered_pair(self):
        units = units_fixture()
        bodies = bodies_fixture(units, {model: {'home': 20, 'shifted': 0.7}
                                        for model in MODELS})
        report = report_mod.build_report(
            PROTOCOL_FIXTURE, bodies=bodies, expected_units=units,
            latency_by_model={model: {'p95': 19.0} for model in MODELS},
            size_by_model={model: {'parameter_count': 32_000_000,
                                   'weight_bytes': 128 * 1024 ** 2,
                                   'peak_vram_bytes': 400 * 1024 ** 2}
                           for model in MODELS},
            source_drift=[], teacher_drift=[], generated_utc='now',
            run_identity={'protocol_digest': 'digest'})
        self.assertEqual(len(report['candidates']), 4)
        for name in ('BC_ONLY_seed5101', 'BC_ONLY_seed5102', 'DISTILLED_seed5101',
                     'DISTILLED_seed5102'):
            self.assertIn(name, report['candidates'])
        result = report_mod.evaluate_acceptance(PROTOCOL_FIXTURE, report)
        self.assertEqual(result['verdict'], 'G05_DEV_GATE_PASS')


class AcceptCliTests(unittest.TestCase):
    """The plan names g05_accept.py as the automatic acceptance entry point."""

    def setUp(self):
        units = units_fixture()
        bodies = bodies_fixture(units, {
            'teacher_ddpm100': {'home': 20, 'shifted': 0.70},
            'BC_ONLY_seed5101': {'home': 20, 'shifted': 0.70},
            'BC_ONLY_seed5102': {'home': 20, 'shifted': 0.70},
            'DISTILLED_seed5101': {'home': 20, 'shifted': 0.70},
            'DISTILLED_seed5102': {'home': 20, 'shifted': 0.70}})
        self.report = report_mod.build_report(
            PROTOCOL_FIXTURE, bodies=bodies, expected_units=units,
            latency_by_model={model: {'p95': 19.0} for model in MODELS},
            size_by_model={model: {'parameter_count': 32_000_000,
                                   'weight_bytes': 128 * 1024 ** 2,
                                   'peak_vram_bytes': 400 * 1024 ** 2}
                           for model in MODELS},
            source_drift=[], teacher_drift=[], generated_utc='now',
            run_identity={'protocol_digest': 'digest'})
        # Scratch outside the project: leaving it inside the tree made every run
        # accumulate directories whenever the host refused the cleanup, and that
        # accumulation eventually made the host's bulk-delete guard time out and
        # kill the test process. See test_g05_resume.TMP_ROOT for the same note.
        self.root = (Path(tempfile.gettempdir()) / 'doastraforgpt_g05_acceptance'
                     / f'accept_{uuid.uuid4().hex}')
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'REPORT.json'
        self.path.write_text(json.dumps(self.report, ensure_ascii=False), encoding='utf-8')
        self.protocol_path = self.root / 'PROTOCOL.json'
        self.protocol_path.write_text(json.dumps(PROTOCOL_FIXTURE, ensure_ascii=False),
                                      encoding='utf-8')

    def tearDown(self):
        # Cleanup is opt-in on this host: its guard terminates the process on a
        # bulk delete, and this fixture's tree is large enough to trip it. Scratch
        # lives in the system temp directory, so leaving it is harmless.
        if os.environ.get('G05_TESTS_CLEAN_SCRATCH') == '1':
            shutil.rmtree(self.root, ignore_errors=True)

    def _accept(self, protocol=None):
        return report_mod.accept(self.report, protocol or PROTOCOL_FIXTURE)

    def test_a_qualifying_report_exits_zero(self):
        self.assertEqual(self._accept(), report_mod.EXIT_PASS)

    def test_a_missing_candidate_exits_four(self):
        report = copy.deepcopy(self.report)
        report['candidates'] = {}
        self.assertEqual(report_mod.accept(report, PROTOCOL_FIXTURE),
                         report_mod.EXIT_GATE_MISS)

    def test_a_broken_integrity_condition_blocks_acceptance(self):
        report = copy.deepcopy(self.report)
        report['integrity']['coverage_complete'] = False
        self.assertEqual(report_mod.accept(report, PROTOCOL_FIXTURE),
                         report_mod.EXIT_INTEGRITY)

    def test_a_report_without_an_integrity_verdict_is_refused(self):
        """A gate must not default a missing integrity field to True."""
        report = copy.deepcopy(self.report)
        del report['integrity']['teacher_frozen']
        with self.assertRaises(ValueError):
            report_mod.accept(report, PROTOCOL_FIXTURE)

    def test_the_entry_point_file_exists_and_delegates(self):
        import importlib.util
        path = ROOT / 'research/deployment_efficiency/g05_accept.py'
        self.assertTrue(path.is_file(), 'the plan names g05_accept.py explicitly')
        spec = importlib.util.spec_from_file_location('g05_accept_entry', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(module.main.__globals__['g05_report'], report_mod)


if __name__ == '__main__':
    unittest.main()
