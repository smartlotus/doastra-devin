"""The attempt 002 notebook is the fixed generator's own output, proven offline."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from research.b1_objective017_deployment import notebook as notebook001
from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.notebook import build
from research.b1_objective017_deployment.overlay import BASE
from research.b1_objective017_deployment.revision002 import notebook002, request002
from research.b1_exposure_screen_20261025.provider_readback import code_identity


class Notebook002Tests(unittest.TestCase):
    def setUp(self):
        self.published = Path(notebook002.OUTPUT_DIR)/notebook002.NOTEBOOK_NAME
        self.assertTrue(self.published.is_file(),
                        'run notebook002 first: ' + str(self.published))
        self.notebook = json.loads(self.published.read_bytes())

    def revision_modules(self):
        here = Path(__file__).resolve().parent
        return [path for path in sorted(here.glob('*.py')) if not path.name.startswith('test_')]

    def test_the_fixed_generator_is_imported_not_forked(self):
        self.assertIs(notebook002.notebook001.build, build)
        forked = []
        for module in self.revision_modules():
            for node in ast.parse(module.read_text(encoding='utf-8')).body:
                if isinstance(node, ast.Assign):
                    names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    if set(names) & {'CODE', 'BOOTSTRAP', 'ENV_SHA'}:
                        forked.append((module.name, names))
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    text = ast.unparse(node)
                    if 'authenticated_api' in text or 'kaggle_adapter' in text:
                        forked.append((module.name, text))
        self.assertEqual(forked, [], 'revision002 must reuse the generator and stay offline')

    def test_published_notebook_declares_kernel_language_and_cell_id(self):
        self.assertEqual(self.notebook['metadata']['kernelspec']['name'], 'python3')
        self.assertEqual(self.notebook['metadata']['kernelspec']['language'], 'python')
        self.assertEqual(self.notebook['metadata']['language_info']['name'], 'python')
        self.assertEqual(self.notebook['nbformat'], 4)
        self.assertGreaterEqual(self.notebook['nbformat_minor'], 5)
        ids = [cell.get('id') for cell in self.notebook['cells']]
        self.assertTrue(ids and all(isinstance(value, str) and value for value in ids), ids)
        self.assertEqual(request002.assert_executable_structure(self.notebook)['cell_ids'], ids)

    def test_published_ast_equals_the_source_request002_prepare_expects(self):
        source = notebook002.expected_reviewed_source()
        self.assertEqual(''.join(self.notebook['cells'][0]['source']), source)
        expected = {'cells': [{'cell_type': 'code', 'source': source}]}
        self.assertEqual(code_identity(self.notebook), code_identity(expected))
        # the same equality the shared gate performs, on the shared packet
        fields = request001.prepare(self.published, notebook002.READBACK)
        self.assertEqual(code_identity(json.loads(fields['text'])), code_identity(expected))
        compile(source, 'pair002', 'exec')
        self.assertIn('BOOTSTRAP=', source)

    def test_the_attempt_001_shape_fails_every_new_assertion(self):
        # red proof: the pre-fix notebook is what attempt 001 actually submitted
        stale = BASE/'packet001/objective017_lifecycle002.ipynb'
        pre_fix = json.loads(stale.read_bytes())
        self.assertIsNone(pre_fix['metadata'].get('kernelspec'))
        self.assertIsNone(pre_fix['cells'][0].get('id'))
        with self.assertRaisesRegex(ValueError, 'kernelspec|metadata'):
            notebook002.prove(pre_fix, notebook002.expected_reviewed_source())
        stripped = json.loads(json.dumps(self.notebook))
        stripped['cells'][0].pop('id')
        with self.assertRaisesRegex(ValueError, 'stable id'):
            notebook002.prove(stripped, notebook002.expected_reviewed_source())
        renamed = json.loads(json.dumps(self.notebook))
        renamed['metadata']['kernelspec']['name'] = 'python'
        with self.assertRaisesRegex(ValueError, 'Unexpected kernelspec name'):
            notebook002.prove(renamed, notebook002.expected_reviewed_source())

    def test_publish_is_deterministic_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            fresh = Path(temp)/'fresh.ipynb'
            build(BASE/'packet001', fresh)
            self.assertEqual(fresh.read_bytes(), self.published.read_bytes())
        before = (self.published.stat().st_mtime_ns,
                  hashlib.sha256(self.published.read_bytes()).hexdigest())
        again = notebook002.publish()
        after = (self.published.stat().st_mtime_ns, again['sha256'])
        self.assertEqual(before, after, 'publish must not rewrite the published notebook')
        self.assertEqual(again['code_ast_sha256'],
                         hashlib.sha256(json.dumps(code_identity(self.notebook)).encode()).hexdigest())

    def test_gate_proof_accepts_pair002_and_refuses_attempt_001(self):
        proof = notebook002.gate_proof()
        self.assertEqual(proof['accepted_slug'], request002.KERNEL)
        self.assertEqual(proof['accepted_title'], request002.TITLE_002)
        self.assertIn('metadata is empty', proof['stale_attempt_001_shape_refused'])
        self.assertEqual(proof['frozen_attempt_001_kernel_still'],
                         'lotus30/doastra-b1-objective017-pair001')
        self.assertEqual(len(proof['dataset_data_sources']), 3)

    def test_receipt_records_a_zero_provider_footprint(self):
        receipt = json.loads((Path(notebook002.OUTPUT_DIR)/notebook002.RECEIPT_NAME).read_bytes())
        self.assertEqual(receipt['provider_calls'], 0)
        self.assertEqual(receipt['derived_kernel'], request002.KERNEL)
        self.assertEqual(receipt['built']['sha256'],
                         hashlib.sha256(self.published.read_bytes()).hexdigest())
        self.assertEqual(receipt['gate']['accepted_slug'], request002.KERNEL)


if __name__ == '__main__':
    unittest.main()
