"""Offline tests for the attempt 002 retrieval and acceptance guards.

These exercise the refusal paths only. They make no provider call and never read the
retrieved capsule, so they stay runnable on the host while a retrieval is in flight.
"""
import json
from pathlib import Path
import tempfile
import unittest

from research.b1_objective017_deployment.packet import ROOT
from research.b1_objective017_deployment.revision002 import accept002, observe002


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=str(ROOT / '.runtime'))
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_document_pattern_excludes_the_results_tar(self):
        self.assertNotIn('RESULTS[.]tar', observe002.ARCHIVE_CODE)
        self.assertIn('ARCHIVE[.]json', observe002.ARCHIVE_CODE)
        self.assertIn('RESULTS[.]tar', str(observe002.observe.OUTPUT_CODE))

    def test_declared_tar_bytes_reads_the_archive_receipt(self):
        folder = self.root / 'out' / 'b1_objective017'
        folder.mkdir(parents=True)
        self.assertEqual(observe002.declared_tar_bytes(self.root / 'out'), (None, None))
        (folder / 'ARCHIVE.json').write_text(json.dumps({'bytes': 1234, 'sha256': 'ab'}))
        needed, receipt = observe002.declared_tar_bytes(self.root / 'out')
        self.assertEqual(needed, 1234)
        self.assertEqual(receipt['sha256'], 'ab')
        (folder / 'ARCHIVE.json').write_text(json.dumps({'sha256': 'ab'}))
        self.assertEqual(observe002.declared_tar_bytes(self.root / 'out'), (None, None))

    def test_journal_validation_rejects_a_foreign_reference(self, ):
        self.assertEqual(observe002.request002.KERNEL,
                         'lotus30/doastra-b1-objective017-uniform-vs-dx4-pair002')
        self.assertNotIn('pair001', observe002.request002.KERNEL)
        self.assertFalse((observe002.JOURNAL / 'SAVE_ERROR.json').exists())


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=str(ROOT / '.runtime'))
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_locate_requires_exactly_one_receipt_beside_the_tar(self):
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            accept002.locate(self.root)
        first = self.root / 'a'
        first.mkdir()
        (first / 'ARCHIVE.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'without RESULTS.tar'):
            accept002.locate(self.root)
        (first / 'RESULTS.tar').write_bytes(b'x')
        self.assertEqual(accept002.locate(self.root), first)
        second = self.root / 'b'
        second.mkdir()
        (second / 'ARCHIVE.json').write_text('{}')
        (second / 'RESULTS.tar').write_bytes(b'y')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            accept002.locate(self.root)

    def test_run_refuses_until_the_retrieval_reports_completion(self):
        retrieval = self.root / 'retrieval'
        retrieval.mkdir()
        (retrieval / 'RETURN.json').write_text(json.dumps(
            {'status': 'DISK_FLOOR_BLOCKED_ARCHIVE_RETAINED'}))
        with self.assertRaisesRegex(ValueError, 'not complete'):
            accept002.run(retrieval, self.root / 'out')
        (retrieval / 'RETURN.json').write_text(json.dumps(
            {'status': 'TAR_SIZE_UNDECLARED_NO_BLIND_DOWNLOAD'}))
        with self.assertRaisesRegex(ValueError, 'not complete'):
            accept002.run(retrieval, self.root / 'out')

    def test_acceptance_inputs_are_the_frozen_paths(self):
        self.assertTrue(accept002.CONTRACT.is_file())
        self.assertTrue(accept002.NOTEBOOK.is_file())
        self.assertTrue((accept002.DATA_ROOT / 'cubeplace_contract.json').is_file())
        self.assertEqual(accept002.NOTEBOOK.name, 'objective017_pair002_lifecycle001.ipynb')


    def test_retrieval_timeout_is_classified_rather_than_crashing(self):
        """A transport fault must not look like a provider outcome.

        The first version of this guard raised AttributeError because it reached for
        host002.Refuse, which does not exist; host002 signals with ValueError. The
        assertion below keeps that mistake from coming back.
        """
        import subprocess
        self.assertFalse(hasattr(observe002.host002, 'Refuse'))

        def boom(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, 5)

        with self.assertRaises(observe002.RetrievalIncomplete) as caught:
            observe002.download('x', ['a'], runner=boom)
        self.assertEqual(caught.exception.code, 'RETRIEVAL_INCOMPLETE')
        self.assertEqual(caught.exception.observed['error_type'], 'TimeoutExpired')
        self.assertFalse(caught.exception.observed['release_verified'])

        def leak(argv, **kwargs):
            raise OSError('WinError 10048 ephemeral port exhausted')

        with self.assertRaises(observe002.RetrievalIncomplete) as caught:
            observe002.download('x', ['a'], runner=leak)
        self.assertEqual(caught.exception.observed['error_type'], 'OSError')


if __name__ == '__main__':
    unittest.main()
