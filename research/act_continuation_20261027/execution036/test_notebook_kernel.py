"""Regression for actual provider failure before the first notebook cell."""
import json
import unittest
from . import test_root as fixtures
from . import root


class NotebookKernel(unittest.TestCase):
    setUp = fixtures.TestRoot.setUp
    tearDown = fixtures.TestRoot.tearDown

    def test_render_supplies_python_kernel_to_notebook_executor(self):
        root.render()
        notebook = json.loads((self.base/'rendered/act019_cloud026.ipynb').read_bytes())
        self.assertEqual(notebook['metadata']['kernelspec']['name'], 'python3')
        self.assertEqual(notebook['metadata']['kernelspec']['language'], 'python')
        self.assertEqual(notebook['metadata']['language_info']['name'], 'python')
        self.assertTrue(notebook['cells'])


if __name__ == '__main__':
    unittest.main()
