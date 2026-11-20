"""Actual delivered evidence plus isolated corruption cases; no provider calls."""
import copy
from pathlib import Path
import unittest
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from .data_acceptance import validate

ROOT=Path(__file__).resolve().parents[2]

class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        p=ROOT/'reports/pusht_dataset192_cloud_readback_20261023/run001/FINAL_ACCEPTANCE.json'
        self.publication=read(p);self.sha=sha(p)
        d=ROOT/'deliverables/pusht_dataset192_20261022'
        self.provider=read(d/'DATASET_PROVIDER_REF.json');self.admission=read(d/'ADMISSION_RECEIPT.json');self.manifest=sha(d/'manifest.json')
    def check(self,value=None,digest=None):
        return validate(value or self.publication,digest or self.sha,self.provider,self.admission,self.manifest)
    def test_actual_acceptance(self):self.assertEqual(self.check()['verified_parts'],41)
    def test_changed_original_bytes(self):
        with self.assertRaises(ValueError):self.check(digest='0'*64)
    def test_missing_release(self):
        v=copy.deepcopy(self.publication);v['source_release']['status']='UNKNOWN'
        with self.assertRaises(ValueError):self.check(v)
    def test_incomplete_readback(self):
        v=copy.deepcopy(self.publication);v['final']['full_readback']['verified_parts']=40
        with self.assertRaises(ValueError):self.check(v)
    def test_foreign_manifest(self):
        v=copy.deepcopy(self.publication);v['final']['full_readback']['manifest_sha256']='0'*64
        with self.assertRaises(ValueError):self.check(v)

if __name__=='__main__':unittest.main()
