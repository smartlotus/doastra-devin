import json
from pathlib import Path
import tempfile
import unittest
from . import diagnostics as d

REPORT = Path(__file__).resolve().parents[3] / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline003_diagnostics'


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=REPORT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / 'home'; self.home.mkdir()
        self.base = self.root / 'base'; self.base.mkdir()
        self.out = self.root / 'out'

    def test_child_failure_exports_without_secret_or_source(self):
        secret = 'UNIQUE_SECRET_TOKEN_ABC987'
        (self.base / 'BOOTSTRAP_ERROR.json').write_text(json.dumps({
            'error_type': 'CalledProcessError', 'context': {'token': secret},
            'stop_requested': False, 'message': secret}))
        (self.base / 'bootstrap_stdout.log').write_text(
            'Traceback (most recent call last):\n'
            '  File "/tmp/cold/research/restore_environment.py", line 70, in restore\n'
            '    FULL_EMBEDDED_SOURCE=' + secret + '\n'
            'subprocess.CalledProcessError: https://host/?X-Amz-Signature=' + secret)
        def fail(*args):
            raise RuntimeError(secret)
        with self.assertRaisesRegex(RuntimeError, secret):
            d.run(fail, {'home': str(self.home), 'config': {'worker_base': str(self.base)}}, 0, self.out)
        raw = (self.out / 'BOOTSTRAP_DIAGNOSTICS.json').read_text()
        for forbidden in (secret, 'https://', 'X-Amz', 'FULL_EMBEDDED_SOURCE'):
            self.assertNotIn(forbidden, raw)
        result = json.loads(raw)
        self.assertEqual(result['scientific_counts'], 'UNKNOWN_WITHOUT_ORIGINAL_RECEIPTS')
        self.assertEqual(result['receipts']['BOOTSTRAP_ERROR.json']['error_type'], 'CalledProcessError')
        self.assertEqual(result['logs']['base/bootstrap_stdout.log']['traceback_frames'],
                         [{'file': 'restore_environment.py', 'line': 70}])

    def test_fixed_budget_and_missing_not_zero(self):
        (self.home / 'worker.private.log').write_bytes(b'x' * (d.LIMIT * 3) + b'\nTimeoutError: private\nrequests.exceptions.ReadTimeout: private\n')
        result = d.collect(self.home, self.base, self.out)
        row = result['logs']['home/worker.private.log']
        self.assertEqual(row['sample_bytes'], d.LIMIT)
        self.assertTrue(row['truncated'])
        self.assertEqual(row['exception_types'], ['ReadTimeout', 'TimeoutError'])
        self.assertEqual(result['receipts']['BOOTSTRAP_READY.json']['state'], 'MISSING')
        self.assertFalse(result['release_verified'])
        self.assertLess((self.out / 'BOOTSTRAP_DIAGNOSTICS.json').stat().st_size, 16384)

    def test_malformed_and_oversize_receipts(self):
        (self.base / 'BOOTSTRAP_ERROR.json').write_text('{')
        (self.base / 'BOOTSTRAP_READY.json').write_bytes(b'x' * (d.LIMIT + 1))
        (self.base / 'OUTER_EXIT.json').write_text(json.dumps({'error_type': ['not scalar'], 'exit_code': 1}))
        result = d.collect(self.home, self.base, self.out)
        self.assertEqual(result['receipts']['BOOTSTRAP_ERROR.json']['parse'], 'INVALID_JSON')
        self.assertEqual(result['receipts']['BOOTSTRAP_READY.json']['state'], 'OVERSIZE_SKIPPED')
        self.assertEqual(result['receipts']['OUTER_EXIT.json']['exit_code'], 1)

    def test_export_failure_does_not_mask_original_and_no_overwrite(self):
        d.collect(self.home, self.base, self.out)
        before = (self.out / 'BOOTSTRAP_DIAGNOSTICS.json').read_bytes()
        def original(*args):
            return 123
        self.assertEqual(d.run(original, {'home': self.home,
            'config': {'worker_base': self.base}}, 0, self.out), 123)
        self.assertEqual(before, (self.out / 'BOOTSTRAP_DIAGNOSTICS.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
