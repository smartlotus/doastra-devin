import ast
import json
import unittest
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha


class PreparedSegmentTests(unittest.TestCase):
    def test_prepared_notebook_binding_is_source_closed(self):
        root=Path(__file__).resolve().parents[2]
        path=root/'research/b1_remaining_kaggle_20261025/segment_initial0_001.ipynb'
        report=root/'reports/b1_remaining_kaggle_20261025/SEGMENT_INITIAL0_BINDING_001.json'
        if not path.exists() or not report.exists():
            self.skipTest('segment preparation not yet materialized')
        binding=read(report);self.assertEqual(binding['notebook_sha256'],sha(path))
        nb=json.loads(path.read_bytes());code=''.join(nb['cells'][0]['source']);ast.parse(code)
        self.assertIn('segment_entry',code);self.assertIn('SEGMENT_INITIAL0_PREPARED_NOT_SUBMITTED',binding['status'])


if __name__=='__main__':unittest.main()
