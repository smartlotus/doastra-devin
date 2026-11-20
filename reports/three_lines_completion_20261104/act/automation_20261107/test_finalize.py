"""In-memory fixtures and isolated publication tests; no acceptance files created."""
import copy
import importlib.util
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finite_chain'))
spec = importlib.util.spec_from_file_location('act_result_finalize', HERE / 'finalize.py')
finalize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finalize)


class ResultTests(unittest.TestCase):
    def unit(self):
        return dict(id='2036103213/target_x_p030/24_7102', root=2036103213,
                    condition='target_x_p030', model_id='24_7102', dose=24, optimization_seed=7102)

    def row(self):
        # Fixed observed ACT044 first-unit counts, kept as an in-memory fixture.
        return dict(**self.unit(), success=True, outcome='SUCCESS', steps=34,
                    counters=dict(control_returned=34, physics_returned=1700, query_entered=6))

    def normalized(self):
        return finalize.normalize(self.row(), self.unit(), 'observed-fixture', True, 44)

    def test_exact_observed_native_counts_and_missing_queries(self):
        row = self.normalized()
        self.assertEqual((row['controls'], row['physics_steps'], row['neural_queries']), (34, 1700, 6))
        missing = self.row()
        missing['counters'].pop('query_entered')
        result = finalize.normalize(missing, self.unit(), 'observed-fixture', False)
        totals = finalize.exact_totals([row, result])
        self.assertIsNone(result['neural_queries'])
        self.assertEqual(totals['controls']['recorded_total'], 68)
        self.assertEqual(totals['neural_queries'], dict(recorded_total=6, recorded_episodes=1,
                                                    missing_episode_ids=[result['id']]))

    def test_identity_and_counter_disagreements_rejected(self):
        row = self.row()
        row['model_id'] = '96_7102'
        with self.assertRaisesRegex(ValueError, 'model_id'):
            finalize.normalize(row, self.unit(), 'fixture', True)
        row = self.row()
        row['counters']['control_returned'] = 35
        with self.assertRaisesRegex(ValueError, 'Control counter'):
            finalize.normalize(row, self.unit(), 'fixture', True)

    def test_descriptive_counts_keep_unknown_and_invalid_denominators(self):
        success = self.normalized()
        unknown = dict(success, outcome='UNKNOWN_OPEN_NO_REPLAY', success=None)
        invalid = dict(success, outcome='INVALID_INITIAL', success=False)
        failure = dict(success, condition='home', outcome='FAILURE', success=False)
        groups = finalize.group_counts([success, unknown, invalid, failure])
        group = groups['model:24_7102']
        self.assertEqual(group, dict(registered_n=4, accepted_n=3, success=1, failure=1,
                                    invalid_initial=1, unknown_no_replay=1,
                                    descriptive_success_fraction_accepted=1 / 3))
        self.assertEqual(groups['condition:target_x_p030']['accepted_n'], 2)
        self.assertEqual(groups['model_condition:24_7102/home']['failure'], 1)

    def closed_audit(self):
        return dict(status='ACT_EXECUTABLE_QUEUE_CLOSED_REHASH_VERIFIED',
                    partition=dict(accepted=382, unknown_no_replay=2, known_unexecuted=0),
                    original_denominator=384, contract_sha256=finalize.CONTRACT,
                    unknown_no_replay=finalize.UNKNOWN, known_unexecuted=[], confirmatory_statistics_allowed=False)

    def test_exact_382_gate_and_unknown_identity(self):
        finalize.require_closed(self.closed_audit())
        for key, changed in [('partition', dict(accepted=381, unknown_no_replay=2, known_unexecuted=1)),
                             ('unknown_no_replay', list(reversed(finalize.UNKNOWN))),
                             ('original_denominator', 382), ('confirmatory_statistics_allowed', True)]:
            audit = copy.deepcopy(self.closed_audit())
            audit[key] = changed
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                finalize.require_closed(audit)

    def test_finalize_calls_actual_audit_before_any_publication(self):
        prefix = self.closed_audit()
        prefix.update(status='ACT_PREFIX_REHASH_VERIFIED',
                      partition=dict(accepted=112, unknown_no_replay=2, known_unexecuted=270))
        with patch.object(finalize.closeout, 'audit', return_value=prefix) as audit, \
                patch.object(finalize, 'load_rows') as load, patch.object(finalize, 'publish') as publish:
            with self.assertRaises(RuntimeError):
                finalize.finalize(44)
            audit.assert_called_once_with(44)
            load.assert_not_called()
            publish.assert_not_called()

    def test_full_in_memory_render_preserves_order_and_unknown_cells(self):
        # Synthetic rows exercise rendering only and are never written as evidence.
        rows = []
        for index in range(384):
            unknown = index < 2
            row = dict(self.normalized(), id=finalize.UNKNOWN[index] if unknown else f'fixture-{index}',
                       outcome='UNKNOWN_OPEN_NO_REPLAY' if unknown else 'FAILURE',
                       success=None if unknown else False, controls=None if unknown else 1000,
                       neural_queries=None, physics_steps=None if unknown else 50000,
                       trajectory_available=False if index < 9 else True)
            rows.append(row)
        contract = {key: 'frozen fixture' for key in ('max_controls', 'serving', 'success_rule',
                    'metric_scope', 'paired_initial_state', 'statistical_unit', 'training_seed_scope',
                    'primary_contrast', 'secondary_contrasts', 'incomplete_policy')}
        audit = dict(self.closed_audit(), outcomes={'FAILURE': 382}, last_accepted=112,
                     native_spend_since_029={'controls': 334000, 'physics_steps': 16700000, 'neural_queries': 55778})
        chain = [(112, {'known_qualification_queries_after': 388})]
        payload = finalize.render(audit, contract, rows, chain, {'sha256': 'fixture', 'bytes': 1})
        csv_rows = list(csv.DictReader(io.StringIO(payload['ACT_RESULTS.csv'].decode())))
        self.assertEqual([r['id'] for r in csv_rows], [r['id'] for r in rows])
        self.assertEqual(csv_rows[0]['success'], '')
        self.assertEqual(csv_rows[0]['controls'], '')
        self.assertEqual(csv_rows[2]['controls'], '1000')
        self.assertEqual(csv_rows[2]['neural_queries'], '')
        summary = json.loads(payload['ACT_SUMMARY.json'])
        self.assertFalse(summary['confirmatory_statistics_allowed'])
        self.assertEqual(summary['exact_recorded_costs']['controls']['recorded_total'], 382000)
        self.assertEqual(len(summary['missing_historical_trajectory_ids']), 7)
        self.assertIn(b'requires all 384 valid outcomes', payload['ACT_RESULT_REPORT.md'])
        self.assertEqual(payload, finalize.render(audit, contract, rows, chain, {'sha256': 'fixture', 'bytes': 1}))

    def test_atomic_directory_resume_and_immutable_idempotence(self):
        with tempfile.TemporaryDirectory(prefix='finalize-test-', dir=HERE) as temp:
            destination = Path(temp) / 'final_results'
            stage = destination.with_name('.final_results.pending')
            stage.mkdir()
            payload = {'ACT_RESULTS.csv': b'fixed,data\n', 'ACT_SUMMARY.json': b'{}\n',
                       'ACT_RESULT_REPORT.md': b'# Fixed report\n'}
            (stage / 'ACT_RESULTS.csv').write_bytes(payload['ACT_RESULTS.csv'])
            (stage / '.writing').write_bytes(b'interrupted bytes')
            self.assertFalse(destination.exists())
            self.assertEqual(finalize.publish(payload, destination), destination)
            before = {p.name: p.stat().st_mtime_ns for p in destination.iterdir()}
            self.assertEqual(finalize.publish(payload, destination), destination)
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in destination.iterdir()})
            self.assertFalse(stage.exists())
            changed = dict(payload, **{'ACT_SUMMARY.json': b'{"changed":true}'})
            with self.assertRaisesRegex(RuntimeError, 'immutable'):
                finalize.publish(changed, destination)
            self.assertEqual((destination / 'ACT_SUMMARY.json').read_bytes(), b'{}\n')

    def test_staging_mismatch_is_preserved_and_not_published(self):
        with tempfile.TemporaryDirectory(prefix='finalize-test-', dir=HERE) as temp:
            destination = Path(temp) / 'final_results'
            stage = destination.with_name('.final_results.pending')
            stage.mkdir()
            (stage / 'ACT_RESULTS.csv').write_bytes(b'other input')
            with self.assertRaisesRegex(RuntimeError, 'staged result differs'):
                finalize.publish({'ACT_RESULTS.csv': b'expected input'}, destination)
            self.assertFalse(destination.exists())
            self.assertEqual((stage / 'ACT_RESULTS.csv').read_bytes(), b'other input')


if __name__ == '__main__':
    unittest.main()
