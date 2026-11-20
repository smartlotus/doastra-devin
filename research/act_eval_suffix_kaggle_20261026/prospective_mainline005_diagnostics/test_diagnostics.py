import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import diagnostics as d

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline005_diagnostics'


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=REPORT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'worker'
        self.base.mkdir()
        self.out = self.root / 'output'

    def put(self, name, value):
        path = self.base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def test_missing_not_zero_and_no_ledger_initialization(self):
        result = d.collect(self.base, self.out)
        self.assertEqual(result['scientific_counts'], 'UNKNOWN_WITHOUT_ORIGINAL_ACCEPTANCE')
        self.assertEqual(result['episodes']['enumeration']['state'], 'MISSING')
        self.assertEqual(list(self.base.iterdir()), [])

    def test_inner_traceback_and_credentials_never_exported(self):
        secret = 'signed-secret-credential'
        self.put('worker_process/stdout.log', (
            'Traceback (most recent call last):\n  File "/private/models.py", line 98, in load\n'
            'RuntimeError: https://example.invalid/?token=' + secret + '\n').encode())
        self.put('work/loads/' + 'a'*32 + '/ERROR.json', dict(error_type='RuntimeError',
            message=secret, counts={'model_load_entered': 2, secret: 99}))
        result = d.collect(self.base, self.out)
        self.assertNotIn(secret, json.dumps(result))
        self.assertNotIn('https://', json.dumps(result))
        self.assertEqual(result['worker_log']['traceback_frames'], [{'file': 'models.py', 'line': 98}])
        self.assertEqual(result['loads']['rows']['a'*32]['ERROR.json']['counts'], {'model_load_entered': 2})

    def test_events_retains_last_complete_snapshot_not_partial(self):
        self.put('work/loads/' + 'b'*32 + '/EVENTS.jsonl',
                 b'{"counts":{"model_load_entered":1}}\n{"counts":{"model_load_entered":2}')
        result = d.collect(self.base, self.out)
        events = result['loads']['rows']['b'*32]['EVENTS.jsonl']
        self.assertEqual(events['last_complete_event_counts'], {'model_load_entered': 1})
        self.assertIn('NOT_TERMINAL', events['interpretation'])

    def test_commit_presence_does_not_accept_science_or_mutate(self):
        path = self.put('work/evaluation/episodes/' + 'c'*64 + '/COMMIT.json',
                        dict(outcome='FAILURE', files={'missing.pt': 'fake'}, token='do-not-export'))
        before = path.read_bytes()
        result = d.collect(self.base, self.out)
        row = result['episodes']['rows']['c'*64]['COMMIT.json']
        self.assertEqual(row['reported_outcome'], 'FAILURE')
        self.assertIn('UNKNOWN', result['scientific_counts'])
        self.assertEqual(path.read_bytes(), before)

    def test_bounds_and_malformed_values(self):
        self.put('worker_process/stdout.log', b'x' * 100)
        self.put('FINAL.json', {'error_type': [], 'outcome': {}, 'counts': None})
        with patch.object(d, 'FILE_CAP', 16), patch.object(d, 'TOTAL_CAP', 20):
            result = d.collect(self.base, self.out)
        self.assertLessEqual(result['bytes_sampled'], 20)
        self.assertTrue(result['worker_log']['truncated'])
        self.assertEqual(result['receipts']['FINAL.json']['state'], 'OVERSIZE_SKIPPED')
        meta = d.receipt(d.Reader(), self.base / 'FINAL.json')
        self.assertEqual(meta['parse'], 'OBJECT')
        self.assertIsNone(meta['counts'])

    def test_enumeration_bound_and_output_no_overwrite(self):
        for index in range(3):
            self.put('work/loads/' + f'{index:032x}' + '/ERROR.json', {'error_type': 'ValueError'})
        with patch.object(d, 'DIRECTORY_CAP', 1):
            result = d.collect(self.base, self.out)
        self.assertEqual(result['loads']['enumeration']['state'], 'DIRECTORY_BOUND_EXCEEDED')
        with self.assertRaises(FileExistsError):
            d.collect(self.base, self.out)
        with self.assertRaises(ValueError):
            d.collect(self.base, self.base / 'nested')

    def test_reparse_guard_and_finally_preserves_original_failure(self):
        with patch.object(d, 'safe_path', return_value=False):
            self.assertEqual(d.Reader().read(self.base / 'private')[0]['state'], 'LINK_SKIPPED')
        def original(payload, started):
            raise RuntimeError('original')
        with self.assertRaisesRegex(RuntimeError, '^original$'):
            d.after(original, {'config': {'worker_base': str(self.base)}}, 0, self.out)
        self.assertTrue((self.out / 'WORKER_DIAGNOSTICS.json').exists())


if __name__ == '__main__':
    unittest.main()
