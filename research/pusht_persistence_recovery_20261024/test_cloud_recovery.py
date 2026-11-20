import json
from pathlib import Path
import tempfile
import unittest

from .cloud_recovery import counts
from .recovery_bundle import allowed, prepare, materialize


class RecoveryTests(unittest.TestCase):
    def test_actual_progress_and_unknown_failure_remain_distinct(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as directory:
            base = Path(directory)
            def write(name, value):
                p = base / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(value))
            self.assertEqual(counts(base)['proven_formal_updates'], 0)
            self.assertFalse(counts(base)['uncommitted_compute_unknown'])
            write('children/qualification_qualify-start/INTENT.json', {})
            self.assertTrue(counts(base)['uncommitted_compute_unknown'])
            write('children/qualification_qualify-start/EXIT.json', {'exit_code': 0})
            self.assertFalse(counts(base)['uncommitted_compute_unknown'])
            write('ORIGINAL_FINALS_VERIFIED.json', {'models': ['24_7101', '96_7101', '24_7102']})
            write('PERSISTENCE_FAILURE_IMPORT_RESULT.json', {'step': 2750})
            write('runs/qualification/QUALIFICATION.json', {'actual_optimizer_updates': 3})
            write('runs/96_7102/STATUS.json', {'event': 'PERSISTENCE_UNKNOWN', 'step': 3000, 'new_optimizer_updates': 250})
            result = counts(base)
            self.assertEqual(result['proven_formal_updates'], 18000)
            self.assertEqual(result['new_formal_optimizer_updates'], 250)
            self.assertTrue(result['uncommitted_compute_unknown'])
            write('runs/96_7102/STATUS.json', {'event': 'COMPLETE_FIXED_FINAL', 'step': 5000, 'new_optimizer_updates': 2250})
            result = counts(base)
            self.assertEqual(result['proven_formal_updates'], 20000)
            self.assertEqual(result['new_formal_optimizer_updates'], 2250)
            self.assertEqual(result['proven_engineering_updates'], 3)
            self.assertFalse(result['uncommitted_compute_unknown'])
            self.assertTrue(result['historical_uncommitted_compute_unknown'])
            self.assertFalse(result['original_gpu_release_confirmed'])

    def test_return_preserves_new_import_and_actual_child_evidence(self):
        names = ['FINAL.json', 'JOB_EXIT.json', 'ORIGINAL_FINALS_VERIFIED.json',
                 'PERSISTENCE_FAILURE_IMPORT_RESULT.json',
                 'runs/96_7102/PERSISTENCE_FAILURE_IMPORT.json',
                 'children/96_7102_recover-vm-loss/EXIT.json']
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as directory:
            root = Path(directory)
            base = root / 'base'
            for name in names:
                self.assertTrue(allowed(name), name)
                p = base / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({'original': name}))
            context = {'task_id': 'test'}
            prepare(base, root / 'parts', context)
            materialize(root / 'parts', root / 'returned', context)
            for name in names:
                self.assertEqual((base / name).read_bytes(), (root / 'returned' / name).read_bytes())
            self.assertFalse(allowed('private/access.json'))
            self.assertFalse(allowed('runs/96_7102/imported_checkpoint/model.pt'))


if __name__ == '__main__':
    unittest.main()
