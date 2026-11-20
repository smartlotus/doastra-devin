import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.maintenance.verified_hardlink_dedup import append, identity, transaction


class TransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.target = self.root / 'source', self.root / 'target'
        self.source.write_bytes(b'original-frozen-data')
        self.target.write_bytes(self.source.read_bytes())
        self.expected = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.journal = self.root / 'journal.jsonl'

    def run_transaction(self):
        return transaction(self.root, self.source, self.target, self.expected, self.journal)

    def test_dedup_and_reentry(self):
        result = self.run_transaction()
        self.assertEqual(result['status'], 'DEDUPLICATED')
        self.assertEqual(identity(self.source)['inode'], identity(self.target)['inode'])
        self.assertEqual(self.run_transaction()['status'], 'ALREADY_LINKED')
        self.assertEqual(self.target.read_bytes(), b'original-frozen-data')

    def test_bad_hash_retains_both_originals(self):
        self.target.write_bytes(b'not-the-source')
        with self.assertRaises(ValueError):
            self.run_transaction()
        self.assertEqual(self.target.read_bytes(), b'not-the-source')
        self.assertFalse(self.journal.exists())

    def test_failed_link_restores_original(self):
        before = identity(self.target)
        with patch('scripts.maintenance.verified_hardlink_dedup.os.link', side_effect=OSError('fixture failure')):
            with self.assertRaises(OSError):
                self.run_transaction()
        self.assertEqual(identity(self.target)['inode'], before['inode'])
        self.assertTrue(json.loads(self.journal.read_text().splitlines()[-1])['original_restored'])

    def test_recover_interrupted_rename(self):
        backup = self.target.with_name(self.target.name + '.dedup-original-20261026')
        append(self.journal, dict(event='intent', target=str(self.target), source=str(self.source),
                                 original=identity(self.target), sha256=self.expected))
        self.target.rename(backup)
        self.assertEqual(self.run_transaction()['status'], 'DEDUPLICATED')
        self.assertFalse(backup.exists())

    def test_unowned_backup_rejected(self):
        self.target.rename(self.target.with_name(self.target.name + '.dedup-original-20261026'))
        with self.assertRaises(ValueError):
            self.run_transaction()
        self.assertFalse(self.target.exists())

    def test_outside_root_refused(self):
        with self.assertRaises(ValueError):
            transaction(self.root, self.source, self.root.parent / 'outside', self.expected, self.journal)


if __name__ == '__main__':
    unittest.main()
