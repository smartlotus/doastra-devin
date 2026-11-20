import ast
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from .test_accounting import A,ROOT
from .runtime import transformed_source,verify_prefix,NATIVE


class RuntimeTests(unittest.TestCase):
    def test_original_native_loops_unchanged(self):
        original=(ROOT/NATIVE).read_bytes()
        revised=transformed_source(original,A['archived_source_members'][NATIVE])
        def loops(text):
            return [ast.dump(n) for n in ast.walk(ast.parse(text)) if isinstance(n,(ast.For,ast.While))]
        self.assertEqual(loops(original.decode()),loops(revised))
        self.assertNotIn("result['native_charged_cumulative']",revised)
        self.assertIn('ledger.cumulative_evidence()',revised)

    def test_source_change_refused(self):
        with self.assertRaises(ValueError):transformed_source(b'changed',A['archived_source_members'][NATIVE])

    def test_actual_six_case_prefix_and_missing_case_rejection(self):
        evidence=ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch009_result001/science_evidence001/evaluation'
        verify_prefix(evidence,A)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):verify_prefix(td,A)


if __name__=='__main__':unittest.main()
