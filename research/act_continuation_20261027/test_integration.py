import json
from pathlib import Path
import tempfile
import unittest
from . import integration as m


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        m.REPORT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=m.REPORT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'worker'
        self.base.mkdir()
        self.payload = {'home': str(self.root / 'home'), 'config': {'worker_base': str(self.base)}}
        self.ns = {}
        exec(m.hook_source(), self.ns)

    def test_original_inner_failure_exports_both_and_preserves_exception(self):
        (self.base / 'worker_process').mkdir()
        (self.base / 'worker_process/stdout.log').write_text(
            'Traceback (most recent call last):\n  File "/private/models.py", line 98, in load\n'
            'RuntimeError: https://invalid/?token=do-not-publish\n')
        failure = RuntimeError('do-not-publish')
        calls = []
        def original(payload, started):
            calls.append((payload, started))
            raise failure
        output = self.root / 'output'
        with self.assertRaises(RuntimeError) as caught:
            self.ns['entry'](original, self.payload, 3, output)
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(calls), 1)
        self.assertTrue((output / 'BOOTSTRAP_DIAGNOSTICS.json').is_file())
        raw = (output / 'WORKER_DIAGNOSTICS.json').read_text()
        self.assertNotIn('do-not-publish', raw)
        self.assertEqual(json.loads(raw)['worker_log']['exception_types'], ['RuntimeError'])

    def test_outer_export_failure_still_exports_inner(self):
        output = self.root / 'output'
        output.mkdir()
        (output / 'BOOTSTRAP_DIAGNOSTICS.json').write_text('old')
        answer = object()
        self.assertIs(self.ns['entry'](lambda *_: answer, self.payload, 1, output), answer)
        self.assertEqual((output / 'BOOTSTRAP_DIAGNOSTICS.json').read_text(), 'old')
        self.assertTrue((output / 'WORKER_DIAGNOSTICS.json').exists())

    def test_missing_evidence_remains_unknown_without_initialization(self):
        output = self.root / 'output'
        self.ns['entry'](lambda *_: 17, self.payload, 1, output)
        result = json.loads((output / 'WORKER_DIAGNOSTICS.json').read_text())
        self.assertIn('UNKNOWN', result['scientific_counts'])
        self.assertEqual(list(self.base.iterdir()), [])

    def test_draft_cannot_launch(self):
        code = ''.join(m.blocked_notebook()['cells'][0]['source'])
        with self.assertRaisesRegex(RuntimeError, 'EXPOSURE_UNRESOLVED'):
            exec(code, {})

    def test_real_original_input_and_immutable_prepare(self):
        before = m.OLD.read_bytes()
        payload = m.original_payload()
        self.assertEqual(payload['config']['worker_base'], payload['config']['cold'])
        target = self.root / 'prepared'
        result = m.prepare(target)
        self.assertFalse(result['launch_allowed'])
        self.assertIsNone(result['next_legal_case'])
        self.assertEqual(result['hook_sha256'], m.sha((target/'bound_diagnostics.py').read_bytes()))
        self.assertEqual((target/'bound_diagnostics.py').read_bytes(), m.hook_source().encode('utf8'))
        self.assertEqual(before, m.OLD.read_bytes())
        with self.assertRaises(FileExistsError):
            m.prepare(target)

    def test_tampered_source_rejected(self):
        path = self.root / 'tampered.py'
        path.write_text('pass')
        with self.assertRaises(ValueError):
            m.pinned(path, m.INNER_SHA)

    def test_actual004_scope_matches_original_ledger_identity(self):
        from .audit import audit, digest
        from research.pusht_formal_eval_20261024.ledger import digest as original_digest
        result = audit()
        self.assertEqual(digest(result['potential_units']), original_digest(result['potential_units']))
        self.assertEqual(len({u['id'] for u in result['potential_units']}), 376)
        self.assertIsNone(result['next_legal_case'])
        self.assertNotIn(result['historical_unknown'][0], {u['id'] for u in result['potential_units']})
        self.assertEqual(result['order_candidate_only']['id'], '2036103201/home/24_7101')


if __name__ == '__main__':
    unittest.main()
