import ast
import hashlib
import json
from pathlib import Path
import unittest
from .submit_screen import NOTEBOOK_SHA

class ScreenBindingTests(unittest.TestCase):
    def test_only_declared_mode_output_and_budget_change(self):
        root=Path(__file__).parent
        original=json.loads((root/'qualification001.ipynb').read_bytes())
        raw=(root/'screen001.ipynb').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),NOTEBOOK_SHA)
        candidate=json.loads(raw)
        a=''.join(original['cells'][0]['source'])
        b=''.join(candidate['cells'][0]['source'])
        expected=a.replace('b1_exposure_qual001','b1_exposure_screen001').replace("'--mode','qualify'","'--mode','screen'").replace('seconds=180,grace=30','seconds=1800,grace=30')
        self.assertEqual(ast.dump(ast.parse(expected)),ast.dump(ast.parse(b)))

if __name__=='__main__':unittest.main()
