"""Cloud-exit evidence reconciliation; no subprocess, provider or model calls."""
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import subprocess


SOURCE = Path(__file__).resolve().parents[2] / 'research' / 'ab_a'
sys.path.insert(0, str(SOURCE))
try:
    cloud = importlib.import_module('a03_mechanism_cloud')
finally:
    sys.path.pop(0)


class CloudReconcileTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        units = [dict(unit_id=f'unit{i}', root_id='root', head=6101, arm=arm,
                      query_seed=1, shadow_seed=2, lag_seed=3, order=i)
                 for i, arm in enumerate(('H6', 'TE', 'H6_shadow'))]
        self.spec = dict(run_id='run', binding='frozen', contract_id='contract', units=units)
        self.fallback = dict(run_id='run', binding='frozen', contract_id='contract',
            status='A03_MECHANISM_SHARD_INCOMPLETE', automatic_replay=False,
            cloud_failure=dict(stage='worker', error_type='TimeoutExpired', error='hard timeout'))

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding='utf8')

    def bound(self, **values):
        return dict(run_id='run', binding='frozen', **values)

    def completed(self):
        return dict(**self.spec['units'][0], status='SUCCESS', controls=23,
                    first_success_control=23, full_success=True, active_trace_sha256='retained')

    def reconcile(self):
        return cloud.reconcile_result(self.spec, self.root, self.fallback)

    def test_hard_timeout_retains_prefix_pending_unknown_and_untouched_suffix(self):
        complete = self.completed()
        budget = self.bound(counts=dict(controls=25, physics_steps=1250), pending='unit1:1:native')
        self.write('EPISODES.json', self.bound(episodes=[complete]))
        self.write('BUDGET.json', budget)
        # A killed gzip writer can leave arbitrary/truncated bytes. Identity
        # suffices; reconciliation must not decompress or reinterpret them.
        (self.root / 'TRACE_unit1.jsonl.gz').write_bytes(b'incomplete gzip')
        result = self.reconcile()
        self.assertEqual(result['episodes'][0], complete)
        self.assertEqual([r['status'] for r in result['episodes']], ['SUCCESS', 'TECHNICAL_UNKNOWN', 'NOT_RUN'])
        self.assertIsNone(result['episodes'][1]['controls'])
        self.assertEqual(result['counts'], budget)
        self.assertEqual((result['units_planned'], result['units_attempted']), (3, 2))
        self.assertFalse(result['automatic_replay'])

    def test_pending_identifies_current_even_before_journal_creation(self):
        self.write('BUDGET.json', self.bound(counts=dict(resets=1), pending='unit0:reset'))
        result = self.reconcile()
        self.assertEqual([r['status'] for r in result['episodes']], ['TECHNICAL_UNKNOWN', 'NOT_RUN', 'NOT_RUN'])

    def test_trace_without_pending_is_unknown_and_never_a_fabricated_completion(self):
        self.write('BUDGET.json', self.bound(counts=dict(controls=1), pending=None))
        (self.root / 'TRACE_unit0.jsonl.gz').write_bytes(b'')
        result = self.reconcile()
        self.assertEqual(result['episodes'][0]['status'], 'TECHNICAL_UNKNOWN')
        self.assertIsNone(result['episodes'][0]['full_success'])
        self.assertIsNone(result['counts']['pending'])

    def test_existing_worker_result_takes_priority_and_preserves_all_scientific_fields(self):
        rows = [self.completed()] + [dict(**u, status='NOT_RUN') for u in self.spec['units'][1:]]
        existing = self.bound(contract_id='contract', status='A03_MECHANISM_SHARD_INCOMPLETE',
            episodes=rows, roots=[dict(root_id='root', physical_root_sha256='fixed')],
            shadow_parity=[dict(equal=True)], failure='worker original failure')
        self.write(cloud.RESULT, existing)
        # A contradictory older prefix must never replace the newer RESULT.
        self.write('EPISODES.json', self.bound(episodes=[]))
        result = self.reconcile()
        self.assertEqual(result['episodes'], rows)
        for key in ('roots', 'shadow_parity', 'failure'):
            self.assertEqual(result[key], existing[key])
        self.assertEqual(result['cloud_failure'], self.fallback['cloud_failure'])

    def test_setup_failure_has_full_not_run_denominator(self):
        result = self.reconcile()
        self.assertEqual([r['status'] for r in result['episodes']], ['NOT_RUN']*3)
        self.assertEqual(result['units_attempted'], 0)
        self.assertNotIn('counts', result)

    def test_materialization_failure_has_no_invented_policy_attempt(self):
        self.write('BUDGET.json', self.bound(counts=dict(resets=2), pending='materialize1:reset'))
        self.assertTrue(all(r['status'] == 'NOT_RUN' for r in self.reconcile()['episodes']))

    def test_foreign_budget_and_reordered_unit_identity_are_rejected(self):
        self.write('BUDGET.json', dict(run_id='other', binding='frozen', counts={}, pending=None))
        with self.assertRaisesRegex(ValueError, 'Foreign'):
            self.reconcile()
        (self.root / 'BUDGET.json').unlink()
        row = self.completed()
        row['order'] = 99
        self.write('EPISODES.json', self.bound(episodes=[row]))
        with self.assertRaisesRegex(ValueError, 'Unbound'):
            self.reconcile()

    def test_saved_roots_survive_partial_result_reconstruction(self):
        roots = [dict(root_id='root', physical_root_sha256='fixed')]
        self.write('ROOTS_MATERIALIZED.json', self.bound(roots=roots))
        self.assertEqual(self.reconcile()['roots'], roots)

    def test_cloud_job_exception_finally_publishes_preserved_prefix_and_unknown(self):
        spec = dict(self.spec, active_seconds=3600, modules={}, runtime={})
        evidence = self.root / spec['run_id']
        complete = self.completed()

        def path(value):
            if str(value) == '/kaggle/working':
                return self.root
            if str(value) == '/kaggle/input':
                return self.root / 'unused-input'
            return Path(value)

        def crash(*args):
            for name, value in (
                ('EPISODES.json', self.bound(episodes=[complete])),
                ('BUDGET.json', self.bound(counts=dict(controls=24), pending='unit1:0:native'))):
                (evidence / name).write_text(json.dumps(value), encoding='utf8')
            raise subprocess.TimeoutExpired('synthetic worker', 3600)

        archive = dict(name='synthetic.tar.gz', bytes=1, sha256='a'*64,
                       files=[dict(name=cloud.RESULT, bytes=1, sha256='b'*64)])
        with patch.object(cloud, 'Path', side_effect=path), \
                patch.object(cloud, 'guard'), patch.object(cloud, 'verify_modules'), \
                patch.object(cloud, 'setup', side_effect=crash), \
                patch.object(cloud, 'archive_evidence', return_value=archive), \
                patch.object(cloud.signal, 'SIGALRM', 14, create=True), \
                patch.object(cloud.signal, 'signal', return_value=0), \
                patch.object(cloud.signal, 'alarm', create=True):
            cloud.cloud_job(spec, self.root / 'unused-source')
        published = json.loads((self.root / cloud.RESULT).read_bytes())
        self.assertEqual(published['episodes'][0], complete)
        self.assertEqual([row['status'] for row in published['episodes']],
                         ['SUCCESS', 'TECHNICAL_UNKNOWN', 'NOT_RUN'])
        self.assertEqual(published['counts']['pending'], 'unit1:0:native')
        self.assertEqual(published['cloud_failure']['error_type'], 'TimeoutExpired')
        self.assertEqual(json.loads((evidence / cloud.RESULT).read_bytes()), published)


if __name__ == '__main__':
    unittest.main()
