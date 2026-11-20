import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import cold_assets as module


class ColdAssetsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.contract=self.root/'CONTRACT.json';self.contract.write_text('{}')
        root=Path(__file__).resolve().parents[2]
        self.provider=json.loads((root/'deliverables/pusht_dataset192_20261022/DATASET_PROVIDER_REF.json').read_text())
        for name,value in [('validate',['checkpoint','selection']),('download_source',{'checkpoint':{'bytes':10}})]:
            mock=patch.object(module,name,return_value=value);mock.start();self.addCleanup(mock.stop)
        usage=patch.object(module.shutil,'disk_usage',return_value=type('Usage',(),{'free':100*1024**3})());usage.start();self.addCleanup(usage.stop)

    def run_restore(self,stop=lambda:None):
        return module.restore(self.root,self.contract,self.provider,None,None,None,stop)

    def test_verified_dataset_precedes_model_restore_and_no_reentry(self):
        calls=[]
        proof=dict(status='INDEPENDENT_ALL_PARTS_AND_ARCHIVE_FULL_SHA256_PASS',bytes=module.DATA_BYTES,sha256=module.DATA_SHA,parts=41)
        def dataset(*args):calls.append('dataset');return proof
        def assets(*args):calls.append('assets');return {'status':'fixture_verified'}
        with patch.object(module,'restore_dataset',side_effect=dataset),patch.object(module,'restore_assets',side_effect=assets):
            self.run_restore()
            self.assertEqual(calls,['dataset','assets'])
            with self.assertRaises(FileExistsError):self.run_restore()
        self.assertEqual(json.loads((self.root/'cold_assets/DATA_RESTORE.json').read_text()),proof)

    def test_partial_readback_never_reaches_model_restore(self):
        with patch.object(module,'restore_dataset',return_value={}),patch.object(module,'restore_assets') as assets:
            with self.assertRaises(ValueError):self.run_restore()
            assets.assert_not_called()
        self.assertTrue((self.root/'cold_assets/FAILURE.json').exists())

    def test_stop_and_wrong_dataset_before_network(self):
        with patch.object(module,'restore_dataset') as get:
            def stop():raise RuntimeError('STOP')
            with self.assertRaises(RuntimeError):self.run_restore(stop)
            self.assertFalse((self.root/'cold_assets').exists())
            self.provider['artifact']['sha256']='0'*64
            with self.assertRaises(ValueError):self.run_restore()
            get.assert_not_called()
