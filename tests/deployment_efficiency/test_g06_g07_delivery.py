"""CPU tests for the G06 confirmation identity and the G07 delivery packager.

Both are preparation for later phases, so the tests pin exactly what must be true
*before* a GPU second is spent: the power arithmetic, the interval arithmetic, the
fail-closed validator (one candidate, fresh window, sample size derived from its own
inputs, gates not relaxed) and the naming discipline of a delivery pack.
"""
from __future__ import annotations

import copy
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g06_confirm as g06  # noqa: E402
from research.deployment_efficiency import g07_compact_delivery as g07  # noqa: E402

REPAIR_PROTOCOL = ROOT / 'reports/deployment_direction_20261004/G05R_PROTOCOL.json'
FROZEN_BC_RUN = ROOT / 'runs/g05_bc_only_seed5101_65eab85e9e4a'


class PowerArithmetic(unittest.TestCase):
    def test_matches_the_documented_formula(self):
        baseline, effect, alpha, power = 0.62, 10.0, 0.05, 0.80
        normal = statistics.NormalDist()
        z_alpha = normal.inv_cdf(1 - alpha / 2)
        z_power = normal.inv_cdf(power)
        p1, p2 = baseline, baseline + effect / 100
        expected = ((z_alpha + z_power) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))
                    / (p1 - p2) ** 2)
        self.assertEqual(g06.power_units(effect, baseline, alpha=alpha, power=power),
                         int(-(-expected // 1)))

    def test_a_smaller_effect_needs_more_resets(self):
        small = g06.power_units(5.0, 0.62)
        large = g06.power_units(15.0, 0.62)
        self.assertGreater(small, large)

    def test_more_power_needs_more_resets(self):
        self.assertGreater(g06.power_units(10.0, 0.62, power=0.95),
                           g06.power_units(10.0, 0.62, power=0.80))

    def test_impossible_inputs_are_refused(self):
        for kwargs in ({'baseline_rate': 0.0, 'effect_pp': 10.0},
                       {'baseline_rate': 1.0, 'effect_pp': 10.0},
                       {'baseline_rate': 0.62, 'effect_pp': 0.0},
                       {'baseline_rate': 0.62, 'effect_pp': 60.0}):
            with self.assertRaises(ValueError):
                g06.power_units(kwargs['effect_pp'], kwargs['baseline_rate'])


class WilsonInterval(unittest.TestCase):
    def test_zero_successes_has_a_positive_upper_bound(self):
        interval = g06.wilson_interval(0, 125)
        self.assertLess(interval['low'], 1e-12)  # exactly 0 up to float error
        self.assertGreater(interval['high'], 0.0)
        self.assertLess(interval['high'], 0.05)

    def test_interval_brackets_the_point_estimate(self):
        interval = g06.wilson_interval(89, 125)
        self.assertAlmostEqual(interval['point'], 89 / 125)
        self.assertLess(interval['low'], interval['point'])
        self.assertGreater(interval['high'], interval['point'])

    def test_more_data_narrows_the_interval(self):
        wide = g06.wilson_interval(8, 125)
        narrow = g06.wilson_interval(80, 1250)
        self.assertLess(narrow['high'] - narrow['low'], wide['high'] - wide['low'])

    def test_invalid_counts_are_refused(self):
        for successes, trials in ((5, 0), (6, 5), (-1, 5)):
            with self.assertRaises(ValueError):
                g06.wilson_interval(successes, trials)


class ConfirmationIdentity(unittest.TestCase):
    """One shared scratch root per class.

    The host guard terminates a process once it has performed too many temporary
    directory removals, so per-test ``TemporaryDirectory`` instances are avoided:
    each test gets a subdirectory instead, which is a plain mkdir.
    """

    @classmethod
    def setUpClass(cls):
        cls._root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._base = Path(cls._root.name)

    @classmethod
    def tearDownClass(cls):
        cls._root.cleanup()

    def setUp(self):
        self.tmp = self._base / self._testMethodName
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.run = self.tmp / 'run'
        self.run.mkdir()
        (self.run / 'RESULT.json').write_text(json.dumps(
            {'schema': 'g05-training-result-v1', 'status': 'COMPLETE', 'updates': 5000,
             'best': {'checkpoint': str(self.run / 'checkpoints' / 'step_005000')},
             'identity_hash': 'a' * 64}), encoding='utf-8')
        self.candidate = g06.candidate_pin(model_id='BC_ONLY_seed5101', run=self.run,
                                           label='FROZEN_BC_CANDIDATE')

    def _build(self, **kwargs):
        params = {'created_utc': '2026-10-05T00:00:00Z', 'candidate': self.candidate,
                  'baseline_rate': 0.62, 'effect_pp': 10.0}
        params.update(kwargs)
        return g06.build_g06_protocol(**params)

    def test_builds_and_validates(self):
        doc = self._build()
        self.assertEqual(doc['protocol_id'], g06.SIX_CONFIRMATION_ID)
        self.assertEqual(doc['power']['units_per_condition'],
                         g06.power_units(10.0, 0.62))
        self.assertEqual(doc['evaluation']['reset_window']['count'],
                         doc['power']['units_per_condition'])
        self.assertEqual(doc['evaluation']['reset_window']['env_reset_base'],
                         g06.G06_RESET_BASE)
        self.assertEqual(doc['objective']['candidates_registered'], 1)
        self.assertTrue(doc['objective']['model_selection_forbidden'])
        self.assertFalse(doc['admission']['execution_enabled'])
        self.assertEqual(g06.validate_g06(doc)['protocol_id'], g06.SIX_CONFIRMATION_ID)

    def test_a_second_candidate_field_is_refused(self):
        doc = self._build()
        doc['candidate_b'] = doc['candidate']
        with self.assertRaises(ValueError):
            g06.validate_g06(doc)

    def test_an_inconsistent_sample_size_is_refused(self):
        doc = self._build()
        broken = copy.deepcopy(doc)
        broken['power']['units_per_condition'] += 10
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)
        broken = copy.deepcopy(doc)
        broken['evaluation']['reset_window']['count'] += 1
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)

    def test_a_consumed_window_is_refused(self):
        with self.assertRaises(ValueError):
            self._build(env_reset_base=20261201)
        with self.assertRaises(ValueError):
            self._build(env_reset_base=20270201)

    def test_gate_relaxation_and_self_authorization_are_refused(self):
        doc = self._build()
        broken = copy.deepcopy(doc)
        broken['admission']['gates']['quality']['home_min'] = 0.70
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)
        broken = copy.deepcopy(doc)
        broken['admission']['execution_enabled'] = True
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)

    def test_selection_rule_and_prohibitions_are_enforced(self):
        doc = self._build()
        broken = copy.deepcopy(doc)
        broken['objective']['selection_rule'] = 'best_by_gate_order'
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)
        broken = copy.deepcopy(doc)
        broken['prohibitions']['no_second_candidate'] = False
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)
        broken = copy.deepcopy(doc)
        broken['candidate']['label'] = 'WHATEVER'
        with self.assertRaises(ValueError):
            g06.validate_g06(broken)

    def test_the_pin_reproduces_the_real_result_hash(self):
        if not FROZEN_BC_RUN.is_dir():
            self.skipTest('the frozen BC_ONLY run is not present')
        pin = g06.candidate_pin(model_id='BC_ONLY_seed5101', run=FROZEN_BC_RUN,
                                label='FROZEN_BC_CANDIDATE')
        self.assertEqual(pin['result_sha256'],
                         g06.sha256_file(FROZEN_BC_RUN / 'RESULT.json'))
        self.assertEqual(pin['updates'], 5000)
        self.assertEqual(pin['status'], 'COMPLETE')

    def test_pending_steps_are_recorded(self):
        doc = self._build()
        self.assertTrue(any('GPU evaluation' in note for note in doc['notes']))


def development_report(*, verdict, passed, size_passed=True):
    return {
        'schema': 'g05-development-report-v1',
        'teacher': {'model_id': 'teacher_ddpm100', 'home_rate': 0.71,
                    'shifted_macro_rate': 0.66},
        'candidates': {'BC_ONLY_seed5101': {'home_rate': 0.8, 'shifted_macro_rate': 0.7}},
        'gate_result': {'verdict': verdict,
                        'candidates': {'BC_ONLY_seed5101': {
                            'passed': passed,
                            'checks': {'size': {'passed': size_passed}}}}},
    }


class DeliveryNaming(unittest.TestCase):
    def test_a_full_pass_is_the_compact_name(self):
        name, passing, rationale = g07.naming(development_report(
            verdict='G05_DEV_GATE_PASS', passed=True))
        self.assertEqual(name, g07.COMPACT_NAME)
        self.assertEqual(passing, ['BC_ONLY_seed5101'])
        self.assertIn('compact', rationale)

    def test_a_size_miss_is_the_accelerated_name(self):
        name, _passing, rationale = g07.naming(development_report(
            verdict='G05_DEV_GATE_PASS', passed=True, size_passed=False))
        self.assertEqual(name, g07.ACCELERATED_NAME)
        self.assertIn('never "compact"', rationale)

    def test_a_quality_miss_produces_no_delivery(self):
        name, passing, rationale = g07.naming(development_report(
            verdict='G05_DEV_GATE_MISS', passed=False))
        self.assertIsNone(name)
        self.assertEqual(passing, [])
        self.assertIn('may not produce a delivery', rationale)

    def test_no_candidates_produces_no_delivery(self):
        report = development_report(verdict='G05_DEV_GATE_MISS', passed=False)
        report['gate_result']['candidates'] = {}
        name, _passing, rationale = g07.naming(report)
        self.assertIsNone(name)
        self.assertIn('nothing to deliver', rationale)


class DeliveryPack(unittest.TestCase):
    """One shared scratch root per class, for the same reason as above."""

    @classmethod
    def setUpClass(cls):
        cls._root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._base = Path(cls._root.name)

    @classmethod
    def tearDownClass(cls):
        cls._root.cleanup()

    def setUp(self):
        self.root = self._base / self._testMethodName
        self.root.mkdir(parents=True, exist_ok=True)
        self.report_path = self.root / 'report.json'
        self.report_path.write_text(json.dumps(development_report(
            verdict='G05_DEV_GATE_PASS', passed=True)), encoding='utf-8')
        self.checkpoint = self.root / 'ckpt'
        self.checkpoint.mkdir()
        (self.checkpoint / 'model.safetensors').write_bytes(b'weights')
        (self.checkpoint / 'config.json').write_text('{}', encoding='utf-8')
        self.probe = self.root / 'probe.json'
        self.probe.write_text(json.dumps({'models': {'CompactACT-2F': {
            'parameter_count': 18_750_000, 'weights_bytes': 75_000_000,
            'latency_ms_p95': 18.49, 'peak_vram_bytes': 128_663_000}}}),
            encoding='utf-8')

    def test_pack_contains_card_manifest_contracts_and_repro(self):
        out, manifest = g07.build(protocol_path=REPAIR_PROTOCOL,
                                  report_path=self.report_path,
                                  checkpoint=self.checkpoint,
                                  out_dir=self.root / 'delivery',
                                  probe_path=self.probe)
        self.assertEqual(manifest['delivered_name'], g07.COMPACT_NAME)
        for name in ('MODEL_CARD.md', 'MANIFEST.json', 'CONTRACTS.json', 'REPRO.md'):
            self.assertTrue((out / name).is_file(), name)
        card = (out / 'MODEL_CARD.md').read_text(encoding='utf-8')
        self.assertIn('simulation only', card)
        self.assertIn('18.49', card)
        self.assertIn('current_frame_only', card)
        # The manifest lists the artifacts it can hash. It cannot hash itself, so
        # MANIFEST.json is present on disk but absent from its own artifact table.
        self.assertEqual(sorted(manifest['artifacts']),
                         ['CONTRACTS.json', 'MODEL_CARD.md', 'REPRO.md'])
        self.assertTrue((out / 'MANIFEST.json').is_file())

    def test_the_manifest_hashes_what_it_delivered(self):
        out, manifest = g07.build(protocol_path=REPAIR_PROTOCOL,
                                  report_path=self.report_path,
                                  checkpoint=self.checkpoint,
                                  out_dir=self.root / 'delivery2')
        for name, expected in manifest['artifacts'].items():
            self.assertEqual(g07.sha256_file(out / name), expected)
        self.assertEqual(manifest['report']['sha256'],
                         g07.sha256_file(self.report_path))
        self.assertEqual(manifest['checkpoint']['digest'],
                         g07.sha256_dir(self.checkpoint)[0])

    def test_a_failed_round_is_not_packaged(self):
        bad = self.root / 'bad.json'
        bad.write_text(json.dumps(development_report(verdict='G05_DEV_GATE_MISS',
                                                     passed=False)), encoding='utf-8')
        with self.assertRaises(SystemExit):
            g07.build(protocol_path=REPAIR_PROTOCOL, report_path=bad,
                      checkpoint=self.checkpoint, out_dir=self.root / 'nope')

    def test_a_foreign_report_schema_is_refused(self):
        bad = self.root / 'foreign.json'
        bad.write_text(json.dumps({'schema': 'something-else'}), encoding='utf-8')
        with self.assertRaises(SystemExit):
            g07.build(protocol_path=REPAIR_PROTOCOL, report_path=bad,
                      checkpoint=self.checkpoint, out_dir=self.root / 'nope2')

    def test_a_missing_checkpoint_is_refused(self):
        with self.assertRaises(SystemExit):
            g07.build(protocol_path=REPAIR_PROTOCOL, report_path=self.report_path,
                      checkpoint=self.root / 'absent', out_dir=self.root / 'nope3')


class ConfirmationRound(unittest.TestCase):
    """The G06 evaluation step: units, verdicts and the refusals in front of it."""

    @classmethod
    def setUpClass(cls):
        cls._root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._base = Path(cls._root.name)

    @classmethod
    def tearDownClass(cls):
        cls._root.cleanup()

    def setUp(self):
        self.root = self._base / self._testMethodName
        self.root.mkdir(parents=True, exist_ok=True)
        run = self.root / 'candidate-run'
        run.mkdir()
        (run / 'RESULT.json').write_text(json.dumps(
            {'schema': 'g05-training-result-v1', 'status': 'COMPLETE', 'updates': 5000,
             'best': {'checkpoint': str(run / 'checkpoints' / 'step_005000')},
             'identity_hash': 'b' * 64}), encoding='utf-8')
        self.doc, self.path = g06.freeze(
            candidate_run=run, model_id='BC_ONLY_seed5101',
            label='FROZEN_DEVELOPMENT_CANDIDATE', baseline_rate=0.62, effect_pp=20.0,
            out=self.root / 'G06_PROTOCOL.json')
        self.digest = g06.digest(self.doc)

    def _bodies(self, candidate_home_only=False, drop=0):
        out = []
        for condition in self.doc['evaluation']['conditions']:
            for seed in range(3):
                ok = True if not candidate_home_only else condition == 'home'
                out.append({'kind': 'quality', 'model_id': 'BC_ONLY_seed5101',
                            'condition': condition, 'reset_seed': seed, 'success': ok})
                out.append({'kind': 'quality', 'model_id': 'teacher_ddpm100',
                            'condition': condition, 'reset_seed': seed, 'success': True})
        return out[:-drop] if drop else out

    def _report(self, bodies, drift=None):
        units = g06.build_units(self.doc, reset_seeds=list(range(3)))
        return g06.confirm_report(self.doc, self.digest, self.root / 'run', bodies,
                                  expected_units=units, source_drift=drift or [])

    def test_units_cover_both_models_and_the_powered_window(self):
        units = g06.build_units(self.doc, reset_seeds=[20270301, 20270302])
        self.assertEqual(len(units), 2 * 5 * 2)
        self.assertEqual(len({unit['unit_id'] for unit in units}), len(units))
        self.assertEqual({unit['role'] for unit in units}, {'baseline', 'candidate'})

    def test_a_clean_round_passes_and_reports_intervals(self):
        report = self._report(self._bodies())
        self.assertEqual(report['verdict'], 'G06_CONFIRM_PASS')
        self.assertEqual(report['coverage']['missing'], 0)
        self.assertEqual(report['candidate_rates']['per_condition']['home']['interval']
                         ['method'], 'wilson')
        self.assertEqual(report['round_character']['candidates_registered'], 1)
        self.assertEqual(report['paired']['pairs'], 15)
        self.assertEqual(report['paired']['ties'], 15)

    def test_a_quality_miss_is_a_miss_not_a_block(self):
        report = self._report(self._bodies(candidate_home_only=True))
        self.assertEqual(report['verdict'], 'G06_CONFIRM_MISS')
        self.assertEqual(report['checks']['home_min'], True)
        self.assertEqual(report['checks']['shifted_macro_min'], False)

    def test_missing_units_block_and_are_never_imputed(self):
        report = self._report(self._bodies(drop=4))
        self.assertEqual(report['verdict'], 'G06_CONFIRM_BLOCKED')
        self.assertEqual(report['coverage']['missing'], 4)
        self.assertEqual(len(report['missing_units']), 4)

    def test_source_drift_blocks_the_round(self):
        report = self._report(self._bodies(), drift=['research/x.py'])
        self.assertEqual(report['verdict'], 'G06_CONFIRM_BLOCKED')
        self.assertEqual(report['checks']['source_hashes_valid'], False)

    def test_the_paired_comparison_counts_wins_and_losses(self):
        bodies = self._bodies()
        for body in bodies:
            if body['model_id'] == 'teacher_ddpm100' and body['condition'] == 'home':
                body['success'] = False  # the candidate beats the teacher on home
        report = self._report(bodies)
        self.assertEqual(report['paired']['wins'], 3)
        self.assertEqual(report['paired']['losses'], 0)

    def test_dry_run_prints_the_plan_and_writes_nothing(self):
        plan = g06.evaluate(self.doc, self.digest, self.root / 'run', dry_run=True)
        self.assertTrue(plan['dry_run'])
        self.assertEqual(plan['episodes'],
                         2 * 5 * self.doc['power']['units_per_condition'])
        self.assertEqual(plan['would_need']['authorized_actions'],
                         ['evaluate-compact-student'])
        self.assertTrue(plan['writes_nothing'])

    def test_evaluate_refuses_without_an_authorization(self):
        with self.assertRaises(SystemExit):
            g06.evaluate(self.doc, self.digest, self.root / 'no-auth')

    def test_evaluate_refuses_an_unfrozen_protocol(self):
        with self.assertRaises(SystemExit):
            g06.main(['evaluate', '--protocol', str(self.root / 'absent.json'),
                      '--dry-run'])

    def test_the_frozen_identity_round_trips(self):
        loaded = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(g06.validate_g06(loaded)['protocol_id'], g06.SIX_CONFIRMATION_ID)
        self.assertEqual(g06.digest(loaded), self.digest)


if __name__ == '__main__':
    unittest.main()
