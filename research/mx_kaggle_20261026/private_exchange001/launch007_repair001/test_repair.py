"""CPU-only exact publication-loop regression; no prefix/model/native imports."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from research.mx_kaggle_20261026.private_exchange001.launch007_repair001 import repair
from research.pusht_act_pool_20261021.portable_unit.manifest import digest

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch007_result001'
PACKET = ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/cold'
SOURCE = PACKET/'research/act_time_mix_20261021/formal_v1/prefix.py'
spec = importlib.util.spec_from_file_location('exact_transport', PACKET/'MX_DRIVE_TRANSPORT.py')
transport = importlib.util.module_from_spec(spec); spec.loader.exec_module(transport)


def publication_loop(raw, directory):
    tree = ast.parse(raw)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    block = next(n for n in ast.walk(run) if isinstance(n, ast.For) and ast.unparse(n.iter) == "sorted(directory.rglob('*'))")
    calls = []
    def publish(path, label):
        generation = 'MX-FORMAL-f6060a1f5ef8-'+label
        transport.identifier(generation)
        calls.append((path.relative_to(directory).as_posix(), generation))
        return {'test_only': True, 'generation': generation}
    values = dict(directory=directory, receipts={}, publish=publish, digest=digest)
    exec(compile(ast.Module(body=[block], type_ignores=[]), '<publication-loop>', 'exec'), values)
    return calls, values['receipts']


class RepairTests(unittest.TestCase):
    def test_original_fails_before_source_or_provider_access(self):
        class FailAPI:
            def __getattr__(self, name):
                raise AssertionError('Provider access attempted')
        store = transport.Store(FailAPI(), private=REPORT/'unused-private')
        with self.assertRaisesRegex(transport.TransportError, 'Invalid bounded identifier'):
            store.put(REPORT/'nonexistent', 'mx01', 'MX-FORMAL-f6060a1f5ef8-PREFIX-MODEL_CALLS.json', '0'*64, 1)
        self.assertFalse((REPORT/'unused-private').exists())
        with self.assertRaises(transport.TransportError):
            publication_loop(SOURCE.read_bytes(), REPORT/'evidence/run/prefix')

    def test_revised_loop_all_actual_files_preserves_receipt_paths(self):
        directory = REPORT/'evidence/run/prefix'
        calls, receipts = publication_loop(repair.revised_bytes(SOURCE), directory)
        expected = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
        self.assertEqual(set(receipts), expected)
        self.assertEqual(len(calls), 9)
        self.assertEqual(len({g for _, g in calls}), len(calls))
        self.assertTrue(all(len(g) <= 160 for _, g in calls))
        self.assertEqual(calls, publication_loop(repair.revised_bytes(SOURCE), directory)[0])

    def test_only_label_expression_changes(self):
        changed = repair.revised_bytes(SOURCE)
        self.assertEqual(changed.replace(repair.NEW, repair.OLD), SOURCE.read_bytes())
        ast.parse(changed)
        self.assertNotEqual(digest('a/b.json'), digest('a-b.json'))

    def test_refuses_drift_and_overwrite(self):
        with tempfile.TemporaryDirectory(dir=REPORT) as tmp:
            source, target = Path(tmp)/'source.py', Path(tmp)/'target.py'
            source.write_bytes(SOURCE.read_bytes()+b'\n')
            with self.assertRaises(ValueError): repair.build(source, target)
            repair.build(SOURCE, target)
            with self.assertRaises(FileExistsError): repair.build(SOURCE, target)


if __name__ == '__main__': unittest.main()
