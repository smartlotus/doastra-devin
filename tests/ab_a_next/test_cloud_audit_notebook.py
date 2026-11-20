"""Inject a synthetic source failure into the actual prepared notebook.

Only paths and the archive parser call are substituted. No historical archive,
provider, policy, optimizer or native runtime is opened by this fixture.
"""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest


TASK = Path(__file__).resolve().parents[2]
PROPOSAL = TASK/'plans/20261112_ab_a_next/cloud_audit_002'


class SandboxNotebook(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == 'pathlib':
            return None  # Supply only the notebook's Path factory below.
        return node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'exec':
            assignment = ast.parse("scope['audit_one'] = synthetic_audit_one").body[0]
            return [node, assignment]
        return node


class PartialNotebookReceipt(unittest.TestCase):
    def test_source_failure_preserves_completed_result_and_refuses_replay(self):
        notebook_path = PROPOSAL/'notebook.ipynb'
        metadata = json.loads((PROPOSAL/'PROPOSAL.json').read_bytes())
        self.assertEqual(hashlib.sha256(notebook_path.read_bytes()).hexdigest(), metadata['notebook']['sha256'])
        notebook = json.loads(notebook_path.read_bytes())
        source = ''.join(notebook['cells'][0]['source'])
        transformed = ast.fix_missing_locations(SandboxNotebook().visit(ast.parse(source)))
        code = compile(transformed, 'synthetic_notebook_failure_fixture', 'exec')
        pins = json.loads((PROPOSAL/'INPUTS.json').read_bytes())
        parent = TASK/'.runtime/static_fixture_tmp'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='synthetic_notebook_', dir=parent) as directory:
            sandbox = Path(directory).resolve()
            self.assertTrue(sandbox.is_relative_to(TASK.resolve()))
            working, inputs = sandbox/'working', sandbox/'input'
            working.mkdir()
            inputs.mkdir()
            for entry in pins['archives']:
                (inputs/entry['uploaded']['name']).write_bytes(b'SYNTHETIC_PLACEHOLDER_NOT_ARCHIVE')

            def cloud_path(value):
                if value == '/kaggle/working':
                    return working
                if value == '/kaggle/input':
                    return inputs
                raise AssertionError('Unexpected notebook filesystem path')
            cloud_path.cwd = lambda: working
            calls = []

            def synthetic_audit_one(path, entry, deadline):
                self.assertTrue(path.resolve().is_relative_to(inputs))
                calls.append(entry['run_id'])
                if len(calls) == 2:
                    raise TimeoutError('SYNTHETIC_SOURCE_FAILURE')
                return dict(result=dict(rows=[dict(unit_id=f'SYNTHETIC_UNIT_{index}', root_id=f'SYNTHETIC_ROOT_{index//12}')
                                                   for index in range(72)]))

            namespace = dict(Path=cloud_path, synthetic_audit_one=synthetic_audit_one)
            with redirect_stdout(io.StringIO()):
                exec(code, namespace)
            receipt_path = working/'AUDIT_COMPUTE_RECEIPT.json'
            receipt = json.loads(receipt_path.read_bytes())
            self.assertEqual(receipt['status'], 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
            self.assertEqual(receipt['completed_sources'], [pins['archives'][0]['run_id']])
            self.assertEqual(receipt['remaining_planned_sources'], [row['run_id'] for row in pins['archives'][1:]])
            self.assertEqual(receipt['current_source'], pins['archives'][1]['run_id'])
            self.assertEqual(receipt['population_rows_completed'], 72)
            self.assertEqual(receipt['error']['type'], 'TimeoutError')
            self.assertFalse(receipt['automatic_replay'])
            self.assertFalse(receipt['durable_accepted'])
            self.assertEqual(receipt['model_loads'], 0)
            self.assertGreaterEqual(receipt['active_seconds'], 0)
            compact = working/'POPULATION_AUDIT_001.json'
            self.assertTrue(compact.is_file())
            self.assertFalse((working/'POPULATION_AUDIT_002.json').exists())
            archive = working/receipt['archive']['name']
            self.assertEqual(archive.stat().st_size, receipt['archive']['bytes'])
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), receipt['archive']['sha256'])
            with tarfile.open(archive, 'r:gz') as bundle:
                manifest = json.load(bundle.extractfile('MANIFEST.json'))
                for member in manifest['files']:
                    body = bundle.extractfile(member['name']).read()
                    self.assertEqual(len(body), member['bytes'])
                    self.assertEqual(hashlib.sha256(body).hexdigest(), member['sha256'])
                self.assertIn('POPULATION_AUDIT_001.json', bundle.getnames())
            with self.assertRaises(FileExistsError):
                exec(code, dict(Path=cloud_path, synthetic_audit_one=synthetic_audit_one))
            self.assertEqual(len(calls), 2)  # No parser call or source replay on the second invocation.


if __name__ == '__main__':
    unittest.main()
