"""Lifecycle tests use synthetic worker behavior; no models or cloud calls."""
import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch
from . import b1_execution as execution
from research.b1_offline_compare_20261024.worker import SCOPE_SHA

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / '.runtime/b1_offline_compare_20261024/inputs001'


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'run'

    def terminal(self):
        return json.loads((self.out / 'TERMINAL.json').read_text())

    def test_no_cuda_never_dispatches_and_no_replay(self):
        with patch.object(execution, 'qualify_runtime', side_effect=RuntimeError('no CUDA')), \
                patch('research.b1_offline_compare_20261024.worker.run') as run:
            with self.assertRaises(RuntimeError): execution.execute(INPUT, self.out)
            run.assert_not_called()
            self.assertFalse(self.terminal()['scientific_dispatch_attempted'])
            with self.assertRaises(FileExistsError): execution.execute(INPUT, self.out)

    def test_missing_result_cannot_be_success(self):
        with patch.object(execution, 'qualify_runtime', return_value={'fixture': True}), \
                patch('research.b1_offline_compare_20261024.worker.run'):
            with self.assertRaisesRegex(ValueError, 'intent'): execution.execute(INPUT, self.out)
        self.assertEqual(self.terminal()['status'], 'FAILED_OR_PARTIAL_NO_REPLAY')

    def test_failure_after_intent_seals_original_partial_evidence(self):
        def fail(inputs, output, boundary):
            scope = json.loads((inputs / 'SCOPE.json').read_text())
            execution.write_new(output.with_name('output.INTENT.json'),
                dict(scope_sha256=SCOPE_SHA, model_id=scope['allowed_model'], queries=16,
                     native_calls=0, optimizer_updates=0, automatic_replay=False))
            raise RuntimeError('Synthetic failure before model creation')
        with patch.object(execution, 'qualify_runtime', return_value={'fixture': True}), \
                patch('research.b1_offline_compare_20261024.worker.run', side_effect=fail):
            with self.assertRaises(RuntimeError): execution.execute(INPUT, self.out)
        receipt = json.loads((self.out / 'RESULT_TRANSPORT.json').read_text())
        self.assertEqual(receipt['audit']['status'], 'INCOMPLETE_UNKNOWN_NO_REPLAY')
        self.assertEqual(receipt['audit']['recorded_started_frames'], [])
        self.assertTrue((self.out / 'RESULTS.tar').is_file())
        self.assertFalse(self.terminal()['provider_persistence_verified'])

    def test_stop_during_qualification_blocks_worker(self):
        def qualify():
            (self.out / 'STOP').write_text('scoped')
            return {'fixture': True}
        with patch.object(execution, 'qualify_runtime', side_effect=qualify), \
                patch('research.b1_offline_compare_20261024.worker.run') as run:
            with self.assertRaisesRegex(RuntimeError, 'STOP'): execution.execute(INPUT, self.out)
            run.assert_not_called()
        self.assertFalse(self.terminal()['scientific_dispatch_attempted'])

    def test_complete_fixture_is_audited_but_not_provider_accepted(self):
        from research.b1_offline_compare_20261024.test_receive import ReceiveTests
        fixture = ReceiveTests('test_complete_archive_recomputes_metrics_and_never_grants_release')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        def complete(inputs, output, boundary):
            shutil.copytree(fixture.output, output)
            shutil.copyfile(fixture.intent, output.with_name('output.INTENT.json'))
        with patch.object(execution, 'qualify_runtime', return_value={'fixture': True}), \
                patch('research.b1_offline_compare_20261024.worker.run', side_effect=complete):
            result = execution.execute(INPUT, self.out)
        self.assertEqual(result['status'], 'WORKER_COMPLETED_LOCAL_ARCHIVE_NOT_PROVIDER_ACCEPTANCE')
        self.assertFalse(result['provider_persistence_verified'])
        receipt = json.loads((self.out / 'RESULT_TRANSPORT.json').read_text())
        self.assertEqual(receipt['audit']['comparison']['positive_dx_mae_120'], 0)


if __name__ == '__main__':
    unittest.main()
