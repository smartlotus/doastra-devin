"""Fixture predictions over original saved rows; never invokes a model."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .compare import compare
from .worker import SCOPE_SHA
from research.b1_cloud_eval_20261021.adapter import read,sha

ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'.runtime/b1_offline_compare_20261024/inputs001'


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.output=Path(tmp.name)
        self.result=read(INPUT/'baseline30/RESULT.json')
        self.result['model_id']='dose120_seed886101'
        self.result['model_sha256']=read(INPUT/'SCOPE.json')['model']['model_sha256']
        environment=self.output/'EXECUTION_ENVIRONMENT.json'
        environment.write_text(json.dumps(dict(torch='fixture',cuda='fixture',device='fixture',
            platform='fixture',scope_sha256=SCOPE_SHA,inference_seed=1944001)),encoding='utf8')
        self.result['execution_environment_sha256']=sha(environment)
        for i in range(16):
            row=read(INPUT/f'baseline30/FRAME_{i:02d}_RESULT.json')
            row['raw_action']=row['teacher']
            self.write_row(i,row)
        self.save_result()

    def write_row(self,i,row):
        path=self.output/f'FRAME_{i:02d}_RESULT.json'
        path.write_text(json.dumps(row),encoding='utf8')
        self.result['row_sha256'][str(i)]=sha(path)

    def save_result(self):
        (self.output/'RESULT.json').write_text(json.dumps(self.result),encoding='utf8')

    def test_metrics_recomputed_from_paired_rows_not_stale_summary(self):
        result=compare(INPUT,self.output)
        self.assertEqual(result['positive_dx_mae_120'],0)
        self.assertAlmostEqual(result['primary_delta'],-result['positive_dx_mae_30'])
        np.testing.assert_array_equal(result['mae120'],[0]*4)
        self.assertEqual(result['positive_dx_magnitude_ratio120'],1)
        for row in result['nonzero_teacher_sign_agreement'].values():
            self.assertEqual(row['matching_sign_count120'],row['nonzero_teacher_count'])

    def test_incomplete_or_wrong_root_rejected(self):
        for key,value in [('status','PARTIAL'),('root',944002),('model_id','dose30_seed886101'),
                          ('stats_sha256','wrong'),('model_sha256','wrong')]:
            with self.subTest(key=key):
                old=self.result[key];self.result[key]=value;self.save_result()
                with self.assertRaises(ValueError):compare(INPUT,self.output)
                self.result[key]=old
        self.save_result()

    def test_changed_memory_rejected_even_with_valid_row_hash(self):
        row=read(self.output/'FRAME_01_RESULT.json')
        row['memory_before']=[999]
        self.write_row(1,row);self.save_result()
        with self.assertRaisesRegex(ValueError,'Paired'):compare(INPUT,self.output)

    def test_corrupt_row_rejected(self):
        (self.output/'FRAME_00_RESULT.json').write_text('{}',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'bytes'):compare(INPUT,self.output)

    def test_missing_environment_rejected(self):
        (self.output/'EXECUTION_ENVIRONMENT.json').unlink()
        with self.assertRaisesRegex(ValueError,'environment'):compare(INPUT,self.output)
