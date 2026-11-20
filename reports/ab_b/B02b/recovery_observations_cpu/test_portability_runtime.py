"""Exercise the frozen portability packaging path using the existing cloud fixture."""
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import portability_entry as entry
from test_cloud_runtime import CloudRuntimeTests, SCRATCH

HERE = Path(__file__).resolve().parent


class PortabilityRuntimeTests(unittest.TestCase):
    def fixture(self, *, witness=True, cmp_status='COMPLETE'):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='portability-package-') as folder:
            root = Path(folder)
            base = (HERE/'cloud_runtime_002.py').read_text(encoding='utf-8')
            derived = root/'cloud_runtime.py'
            derived.write_text(entry.runtime_source(base), encoding='utf-8')
            existing_test = HERE/'test_cloud_runtime.py'
            text = existing_test.read_text(encoding='utf-8')
            old = "        spec['contract_id'] = sha256("
            new = "        spec['portability'] = {'max_comparisons': 2144}\n"+old
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)
            old = "            (output/'NATIVE_RUNTIME.json').write_text(json.dumps({'model_instances': 0}))"
            new = old+"""
            if witness:
                (output/'PORTABILITY_COMPARISONS.jsonl').write_bytes(b'{}\\n')
                (output/'PORTABILITY_READOUT.json').write_text(json.dumps(
                    {'contract_id': spec['contract_id'], 'status': cmp_status,
                     'comparisons': 2144 if cmp_status == 'COMPLETE' else 1}))
"""
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)
            old = '        def worker(*args, **kwargs):\n'
            new = old+"""            if 'shutil.rmtree' in repr(args):
                return None
"""
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)
            namespace = dict(__name__='portability_fixture', __file__=str(existing_test),
                             witness=witness, cmp_status=cmp_status)
            exec(compile(text, 'pinned-cloud-fixture', 'exec'), namespace)
            # The fixture obtains the worker source from its own directory.
            namespace['HERE'] = root
            run_root = root/'run'
            run_root.mkdir()
            result, work, _ = namespace['CloudRuntimeTests']().fixture(run_root)
            with tarfile.open(work/'AB_B_B02A_NATIVE.tar') as tar:
                files = tar.getnames()
            return result, files

    def test_complete_worker_and_matching_comparison_witness_are_bound_in_terminal(self):
        result, members = self.fixture()
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['portability_readout']['comparisons'], 2144)
        self.assertIn('PORTABILITY_READOUT.json', members)
        self.assertIn('PORTABILITY_COMPARISONS.jsonl', members)

    def test_complete_worker_requires_complete_comparison_witness(self):
        for witness, status in [(False, 'COMPLETE'), (True, 'INCOMPLETE')]:
            with self.subTest(witness=witness, comparison_status=status):
                result, _ = self.fixture(witness=witness, cmp_status=status)
                self.assertEqual(result['status'], 'INCOMPLETE')
                self.assertEqual(result['failure']['type'], 'MissingPortabilityEvidence')


if __name__ == '__main__':
    unittest.main(verbosity=2)
