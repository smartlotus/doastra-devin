"""Admission rejects changed evidence and reuse of either consumed allocation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from research.b1_confirmed_bootstrap_20261024.predecessor import RELATIVE, validate_predecessor

ROOT = Path(__file__).resolve().parents[2]


class PredecessorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / RELATIVE
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes((ROOT / RELATIVE).read_bytes())
        self.binding = dict(run_dir=str(self.root / 'reports/new_scope/run001'))
        self.bind()

    def bind(self):
        self.binding['immediate_predecessor_sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_actual_unknown_outcomes_are_preserved(self):
        self.assertEqual(validate_predecessor(self.root, self.binding)['source_transfer_outcome'], 'UNKNOWN_FIRST_PUT')

    def test_changed_bytes_are_rejected(self):
        self.path.write_bytes(self.path.read_bytes() + b'\n')
        with self.assertRaises(ValueError):
            validate_predecessor(self.root, self.binding)

    def test_rehashed_false_release_is_rejected(self):
        value = json.loads(self.path.read_bytes())
        value['release'] = 'RELEASE_CONFIRMED'
        self.path.write_text(json.dumps(value))
        self.bind()
        with self.assertRaises(ValueError):
            validate_predecessor(self.root, self.binding)

    def test_both_predecessor_runs_are_rejected(self):
        for name in ('b1_range_successor_20261024', 'b1_formal30_20261024'):
            self.binding['run_dir'] = str(self.root / 'reports' / name / 'run001')
            with self.assertRaises(ValueError):
                validate_predecessor(self.root, self.binding)


if __name__ == '__main__':
    unittest.main()
