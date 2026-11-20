"""Offline review probes; no provider, credential loading, or sockets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from research.kaggle_adapter_20261024 import kernel_collect045 as c


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch('socket.socket.connect', side_effect=AssertionError('NO NETWORK')))
        self.stack.enter_context(patch('socket.create_connection', side_effect=AssertionError('NO NETWORK')))
        report = c.REPORT_ROOT / 'review'
        report.mkdir(parents=True, exist_ok=True)
        self.temp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='fixture_', dir=report)))

    def loop(self, clock, fail=False):
        calls = []
        def bounded(operation, payload, seconds, **kwargs):
            calls.append(operation)
            if fail:
                raise RuntimeError('Readonly operation failed: ResumeRejected')
            if operation == 'finalize':
                return dict(status='SHA_VERIFIED')
            return dict(status='READY_TO_VERIFY' if len(calls) == 9 else 'PARTIAL_VERIFIED_FOR_RESUME',
                        accepted_state=str(Path(payload['destination']) / 'ACCEPTED.json'))
        with patch.object(c, 'REPORT_ROOT', self.temp / 'reports'), \
             patch.object(c.transfer, 'PRIVATE', self.temp / 'private'), \
             patch.object(c, 'bounded', side_effect=bounded), \
             patch.object(c.subprocess, 'run'), \
             patch.object(c.time, 'monotonic', side_effect=clock), \
             patch.dict(c.os.environ, USERDOMAIN='OFFLINE', USERNAME='fixture'), \
             patch.object(sys, 'argv', ['review', '--attempt', 'mock']), \
             contextlib.redirect_stdout(io.StringIO()):
            c.main()
        return calls, json.loads((self.temp / 'reports/mock/RESULT.json').read_text())

    def test_nine_complete_chunks_finalize_once(self):
        calls, result = self.loop(lambda: 0)
        self.assertEqual(calls, ['chunk'] * 9 + ['finalize'])
        self.assertEqual(result['status'], 'SHA_VERIFIED')

    def test_budget_after_ready_does_not_falsely_finalize(self):
        calls, result = self.loop(iter([0] * 28 + [800, 800]).__next__)
        self.assertEqual(calls, ['chunk'] * 9)
        self.assertEqual(result['status'], 'COLLECTION_BUDGET_ENDED')
        self.assertTrue(result['latest_prior'].endswith('ACCEPTED.json'))
        self.assertFalse(result['scientific_acceptance'])

    def test_failure_stops_first_and_only_class_is_public(self):
        calls, result = self.loop(lambda: 0, fail=True)
        self.assertEqual(calls, ['chunk'])
        self.assertEqual(result['worker_error_type'], 'ResumeRejected')
        self.assertNotIn('message', result)

    def test_full_worker_deducts_binding_elapsed_time(self):
        # Owner fix: the 285-second parent wait gives worker deadline 275;
        # after 60 seconds binding, curl must finish within another 210.
        elapsed = [0]
        response = NS(headers={}, close=lambda: None)
        def exact_response(api):
            elapsed[0] = 60
            return response, {'source': 'offline'}
        account = NS(authenticated_api=lambda: object())
        pipe = Mock()
        with patch.dict(sys.modules, {'research.kaggle_adapter_20261024.account': account}), \
             patch.object(c.transfer, 'PRIVATE', self.temp), \
             patch.object(c.transfer, 'exact_response', side_effect=exact_response), \
             patch.object(c.transfer.ranges.previous, 'curl_config', return_value='offline'), \
             patch('shutil.disk_usage', return_value=NS(free=10**12)), \
             patch.object(c.time, 'monotonic', side_effect=lambda: elapsed[0]), \
             patch.object(c.transfer.ranges, 'curl_transfer', return_value=28) as curl, \
             patch('requests.sessions.Session.send'):
            c.full_archive_worker(pipe, 'chunk', {'destination': str(self.temp), 'deadline': 275})
        self.assertEqual(curl.call_args.args[3], 210)
        self.assertLess(elapsed[0] + curl.call_args.args[3] + 1, 285)
        self.assertEqual(pipe.send.call_args.args[0]['result']['status'], 'FAILED_RETAIN_PARTIAL')


if __name__ == '__main__':
    unittest.main()
