"""Offline receipt fixtures: provider completion never implies acceptance."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from research.b1_remaining_kaggle_20261025.campaign_status import digest, main, snapshot


class StatusTests(unittest.TestCase):
    def setUp(self):
        # Test fixtures stay inside the sole permitted project root.
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.runtime')
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.controller = dict(schema='b1.segment-controller.v1', status='READY_FOR_NEXT_SEGMENT',
                               committed_units=[], runtime_revision_sha256='f' * 64,
                               stop_requested=False)
        self.write('controller.json', self.controller)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def accept(self, index):
        model = 'dose30_seed886102'
        step = index * 1000
        unit_id = model + ('/initial0' if index == 0 else f'/step{step}')
        updates = 0 if index == 0 else 1000
        receipt = dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
                       unit=dict(id=unit_id, model=dict(id=model), optimizer_updates=updates),
                       optimizer_updates=updates, cumulative_model_step=step,
                       runtime_revision_sha256='f' * 64, provider_artifact_verified=True)
        self.write(f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json', receipt)
        self.controller['committed_units'].append(dict(index=index, unit_id=unit_id, receipt_sha256=digest(receipt)))
        self.write('controller.json', self.controller)

    def provider(self, status='COMPLETE'):
        submission = dict(kernel_id=140885566, version=1,
                          ref='lotus30/doastra-b1-dose30-seed886102-step1000-batch001')
        self.write('unit001/lifecycle/SUBMISSION.json', submission)
        self.write('unit001/BATCH_OBSERVATION.json', dict(status=status, submission=submission,
                                                       observed_utc='2026-10-26T02:59:39+00:00'))

    def test_complete_and_running_are_not_acceptance(self):
        self.accept(0)
        for status in ('RUNNING', 'COMPLETE'):
            self.provider(status)
            result = snapshot(self.root)
            self.assertEqual(result['accepted_optimizer_updates'], 0)
            self.assertEqual(result['completed_models'], 0)
            self.assertEqual(result['units'][1]['provider_status'], status)
            self.assertFalse(result['units'][1]['accepted'])

    def test_accepted_training_and_model_completion(self):
        self.accept(0)
        self.accept(1)
        self.assertEqual(snapshot(self.root)['accepted_optimizer_updates'], 1000)
        for index in range(2, 11):
            self.accept(index)
        result = snapshot(self.root)
        self.assertEqual(result['accepted_optimizer_updates'], 10000)
        self.assertEqual(result['completed_models'], 1)

    def test_missing_or_corrupt_receipt_is_unknown(self):
        self.accept(0)
        self.accept(1)
        path = self.root / 'unit001/export/B1_PREDECESSOR_ACCEPTANCE.json'
        path.unlink()
        self.assertEqual(snapshot(self.root)['accepted_optimizer_updates'], 'UNKNOWN')
        path.write_text('{partial', encoding='utf-8')
        result = snapshot(self.root)
        self.assertEqual(result['completed_models'], 'UNKNOWN')
        self.assertTrue(result['issues'])

    def test_hash_mismatch_and_duplicate_not_double_counted(self):
        self.accept(0)
        self.accept(1)
        self.controller['committed_units'].append(self.controller['committed_units'][1])
        self.write('controller.json', self.controller)
        result = snapshot(self.root)
        self.assertEqual(result['accepted_optimizer_updates'], 'UNKNOWN')
        self.assertEqual(result['verified_updates_lower_bound'], 1000)
        self.controller['committed_units'] = self.controller['committed_units'][:2]
        self.controller['committed_units'][1]['receipt_sha256'] = '0' * 64
        self.write('controller.json', self.controller)
        self.assertEqual(snapshot(self.root)['accepted_optimizer_updates'], 'UNKNOWN')

    def test_stale_pid_does_not_claim_live_and_read_is_non_mutating(self):
        self.write('HOST_LAUNCH.json', dict(Id=123, HasExited=False))
        self.provider()
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result = snapshot(self.root)
        self.assertEqual(result['process_liveness'], 'UNKNOWN')
        after = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_errors_manual_url_and_historical_error(self):
        self.provider()
        self.write('unit001/UNIT_ERROR.json', dict(error_type='RuntimeError'))
        self.write('unit001/MANUAL_CANCEL_REQUIRED.json', dict(status='USER_CANCEL_NEEDED_RELEASE_UNCONFIRMED'))
        result = snapshot(self.root)
        self.assertTrue(result['blockers'])
        self.assertEqual(result['units'][0]['manual_url'], 'https://www.kaggle.com/code/lotus30/doastra-b1-dose30-seed886102-step1000-batch001')
        self.accept(0)
        self.accept(1)
        result = snapshot(self.root)
        self.assertFalse(result['blockers'])
        self.assertTrue(result['units'][1]['error_is_historical'])

    def test_missing_and_bad_optional_shapes_do_not_crash(self):
        self.write('unit001/PROGRESS.json', [])
        self.write('unit001/BATCH_TERMINAL_0.json', dict(after=dict(metadata=[])))
        self.write('controller.json', dict(committed_units='bad'))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--campaign', str(self.root), '--json']), 0)
        self.assertEqual(json.loads(output.getvalue())['accepted_optimizer_updates'], 'UNKNOWN')

    def test_wrong_provider_identity_is_unknown(self):
        self.provider()
        self.write('unit001/BATCH_OBSERVATION.json', dict(status='COMPLETE', submission=dict(kernel_id=9)))
        self.assertEqual(snapshot(self.root)['units'][0]['provider_status'], 'UNKNOWN')


if __name__ == '__main__':
    unittest.main()
