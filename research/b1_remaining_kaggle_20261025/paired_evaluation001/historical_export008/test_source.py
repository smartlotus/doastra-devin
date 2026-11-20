import copy
import ast
from pathlib import Path
import unittest
from . import source

ROOT = Path(__file__).resolve().parents[4]


class HistoricalIdentityTests(unittest.TestCase):
    def setUp(self):
        self.proof = source.read(ROOT / 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/historical_export008/SOURCE_PREFLIGHT.json')
        self.data = source.read(ROOT / '.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        self.recipe = self.proof['training_contract']['recipe']

    def validate(self, proof=None, recipe=None):
        p = proof or self.proof
        return source.validate_metadata(p['record'], p['run'], p['summary'], p['prior_export'],
                                        self.data, recipe or self.recipe)

    def test_actual_history_reproduces_exact_training_contract(self):
        self.assertEqual(source.digest(self.validate()), source.TRAINING)

    def test_data_only_outer_cannot_replace_historical_training_outer(self):
        p = copy.deepcopy(self.proof)
        p['run']['outer_contract'] = '89796c7ec0c9cc9fb867ce88ffe69536cbbb6d96a040729f1ca753dd572ac34b'
        with self.assertRaises(ValueError):
            self.validate(p)

    def test_other_checkpoint_is_rejected(self):
        p = copy.deepcopy(self.proof)
        p['record']['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.validate(p)

    def test_changed_recipe_is_rejected(self):
        recipe = dict(self.recipe, action_steps=8)
        with self.assertRaisesRegex(ValueError, 'training contract'):
            self.validate(recipe=recipe)

    def test_prepared_worker_is_deterministic_and_uses_historical_entry(self):
        from .prepare import generated, HERE
        worker, notebook = generated()
        self.assertEqual(worker.encode(), (HERE / 'prepared/worker.py').read_bytes())
        self.assertEqual(notebook, source.read(HERE / 'prepared/notebook.ipynb'))
        self.assertNotIn("rglob('B1_PREDECESSOR_ACCEPTANCE.json')", worker)
        self.assertIn('historical_export008.bridge import export', worker)
        self.assertNotIn('FINAL_BINDING=', worker)

    def test_outer_supervisor_is_unchanged(self):
        from .prepare import generated, old
        _, notebook = generated()
        original = source.read(old.HERE / 'notebook.ipynb')
        def skeleton(value):
            tree = ast.parse(''.join(value['cells'][0]['source']))
            tree.body = [n for n in tree.body if not (isinstance(n, ast.Expr)
                         and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'worker.write_bytes')]
            return ast.dump(tree, include_attributes=False)
        self.assertEqual(skeleton(notebook), skeleton(original))


if __name__ == '__main__':
    unittest.main()
