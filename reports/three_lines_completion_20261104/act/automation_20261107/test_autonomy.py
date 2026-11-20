"""Regression checks for the actual queue's retry and exclusive-send boundaries."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

STAGE = Path(__file__).resolve().parent
LIVE = STAGE.parent / 'finite_chain'
sys.path[:0] = [str(STAGE), str(LIVE)]
import autonomy
import common


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tx = self.root / 'dispatch/save'
        self.tx.mkdir(parents=True)
        self.acceptance = self.root / 'ACCEPTANCE.json'
        self.deadline = autonomy.time.monotonic() + 60
        self.patches = [
            patch.object(autonomy, 'transaction', return_value=self.tx),
            patch.object(autonomy, 'observer', return_value=self.root / 'observer'),
            patch.object(autonomy, 'acceptance_path', return_value=self.acceptance),
            patch.object(autonomy, 'require_running_allowed'),
            patch.object(autonomy, 'backoff'),
        ]
        for item in self.patches:
            item.start()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)

    def saved(self):
        (self.tx / 'SAVE_RESPONSE.json').write_text(json.dumps(dict(
            kernelId=123, versionNumber=1, ref=common.reference(46))))
        return subprocess.CompletedProcess([], 0, stdout=b'{}', stderr=b'')

    def test_quota_wait_uses_one_next_submission(self):
        quota = dict(status='GPU_QUOTA_INSUFFICIENT', available_seconds=0, next_refresh='later')
        calls = [subprocess.CompletedProcess([], 23, stdout=json.dumps(quota).encode(), stderr=b''), None]
        def provider(*args, **kwargs):
            value = calls.pop(0)
            return value if value is not None else self.saved()
        with patch.object(autonomy.controller, 'provider_call', side_effect=provider) as submit:
            autonomy.submit(46, self.deadline)
        self.assertEqual(submit.call_count, 2)
        self.assertFalse(calls)

    def test_pre_send_network_failure_can_resume_same_transaction(self):
        calls = [subprocess.CompletedProcess([], 1, stdout=b'', stderr=b'requests.exceptions.ConnectionError'), None]
        def provider(*args, **kwargs):
            value = calls.pop(0)
            return value if value is not None else self.saved()
        with patch.object(autonomy.controller, 'provider_call', side_effect=provider) as submit:
            autonomy.submit(46, self.deadline)
        self.assertEqual([c.args for c in submit.call_args_list], [('save-resume', 46)] * 2)

    def test_attempt_without_response_never_sends_again(self):
        (self.tx / 'SAVE_ATTEMPT.json').write_text('{}')
        with patch.object(autonomy.controller, 'provider_call') as submit:
            with self.assertRaisesRegex(RuntimeError, 'uncertain'):
                autonomy.submit(46, self.deadline)
        submit.assert_not_called()

    def test_timeout_after_send_never_retries(self):
        def timeout(*args, **kwargs):
            (self.tx / 'SAVE_ATTEMPT.json').write_text('{}')
            raise subprocess.TimeoutExpired('provider', 600)
        with patch.object(autonomy.controller, 'provider_call', side_effect=timeout) as submit:
            with self.assertRaisesRegex(RuntimeError, 'send boundary'):
                autonomy.submit(46, self.deadline)
        self.assertEqual(submit.call_count, 1)

    def test_existing_acceptance_skips_second_acceptance(self):
        self.acceptance.write_text('{}')
        record = {'formal_partition_after': {'accepted': 132}}
        with patch.object(autonomy, 'acceptance_chain', return_value=[(46, record)]), \
             patch.object(autonomy.controller, 'finish') as finish:
            self.assertEqual(autonomy.finish(46, self.deadline), record)
        finish.assert_not_called()

    def test_integrity_failure_is_not_retried(self):
        with patch.object(autonomy.controller, 'finish', side_effect=AssertionError('hash mismatch')) as finish:
            with self.assertRaisesRegex(AssertionError, 'hash mismatch'):
                autonomy.finish(46, self.deadline)
        self.assertEqual(finish.call_count, 1)

    def test_incomplete_get_retries_same_revision(self):
        result = {'verified': True}
        with patch.object(autonomy.controller, 'finish', side_effect=[autonomy.controller.IncompleteMember('x'), result]) as finish:
            self.assertEqual(autonomy.finish(46, self.deadline), result)
        self.assertEqual([c.args for c in finish.call_args_list], [(46,), (46,)])

    def test_writer_lock_rejects_second_owner(self):
        with common.lock(self.root / '.lock'):
            with self.assertRaises(OSError):
                with common.lock(self.root / '.lock'):
                    self.fail('Second writer acquired lock')

    def test_readonly_helper_timeout_is_retryable(self):
        with patch.object(autonomy.subprocess, 'run', side_effect=subprocess.TimeoutExpired('read', 1800)):
            with self.assertRaises(autonomy.RetryableRead):
                autonomy.host_call(['read'], 46, 'fixture')


if __name__ == '__main__':
    unittest.main()
