import subprocess
import contextlib
import io
import sys
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .observe import operation, remaining
from . import observe as observer


class ObserverTests(unittest.TestCase):
    def test_status_program_queries_original_version(self):
        # Execute the actual child query with a labelled provider fixture. A
        # newer notebook version must not select the status of that newer run.
        api = Mock()
        api.kernels_status.side_effect = lambda ref: SimpleNamespace(
            to_dict=lambda: {'status': 'COMPLETE' if ref.endswith('/1') else 'RUNNING'})
        account = SimpleNamespace(authenticated_api=lambda: api)
        output = io.StringIO()
        with patch.dict(sys.modules, {'research.kaggle_adapter_20261024.account': account}), patch.object(
                sys, 'argv', ['query', observer.KERNEL]), contextlib.redirect_stdout(output):
            exec(observer.STATUS_CODE, {})
        api.kernels_status.assert_called_once_with(observer.KERNEL+'/1')
        self.assertEqual(json.loads(output.getvalue()), {'status': 'COMPLETE'})

    def test_operation_uses_smaller_original_remaining_and300(self):
        runner = Mock(return_value=SimpleNamespace(returncode=0, stdout='{"status":"RUNNING"}'))
        self.assertEqual(operation('pass', [], 1200, runner=runner, clock=lambda:1000), {'status':'RUNNING'})
        self.assertEqual(runner.call_args.kwargs['timeout'], 200)
        self.assertEqual(remaining(2000, clock=lambda:1000), 300)

    def test_timeout_is_not_retried_or_relabelled_complete(self):
        runner = Mock(side_effect=subprocess.TimeoutExpired('query', 5))
        with self.assertRaises(subprocess.TimeoutExpired):
            operation('pass', [], 1005, runner=runner, clock=lambda:1000)
        runner.assert_called_once()
        with self.assertRaises(TimeoutError):
            operation('pass', [], 999, runner=runner, clock=lambda:1000)
        runner.assert_called_once()

    def test_nonfinite_deadline_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                remaining(value)

    def test_transient_query_then_original_terminal_retrieval(self):
        with tempfile.TemporaryDirectory(dir=observer.ROOT/'.runtime/b1_objective017_deployment') as temp:
            root = Path(temp)
            submission = root/'submission.json'
            submission.write_text(json.dumps({'ref': '/code/'+observer.KERNEL, 'versionNumber': 1, 'kernelId': 7}))
            clock = root/'clock.json'
            clock.write_text(json.dumps({'submitted_at_epoch': 900, 'total_seconds': 2400}))
            responses = [subprocess.TimeoutExpired('query', 5), {'status': 'COMPLETE'},
                         {'metadata': {'id': 7, 'currentVersionNumber': 1}},
                         {'status': 'DOWNLOAD_RETURNED_NOT_ACCEPTANCE', 'files': []}]
            with patch.object(observer, 'operation', side_effect=responses) as op, patch.object(
                    observer.time, 'time', return_value=1000), patch.object(observer.time, 'sleep') as sleep:
                observer.observe(submission, clock, root/'result')
            sleep.assert_called_once_with(30)
            self.assertEqual(op.call_count, 4)
            self.assertEqual(op.call_args_list[-1].args[2], 1900)
            result = json.loads((root/'result/RETURN.json').read_bytes())
            self.assertFalse(result['release_verified'])
            observations = [json.loads(line) for line in (root/'result/OBSERVATIONS.jsonl').read_text().splitlines()]
            self.assertEqual(observations[0]['observation'], 'QUERY_UNKNOWN_NOT_TERMINAL')
            self.assertEqual(observations[1]['provider']['status'], 'COMPLETE')


if __name__ == '__main__':
    unittest.main()
