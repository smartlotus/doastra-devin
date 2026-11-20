"""Restoration sequencing tests; native/model qualification is deliberately absent."""
import copy
import json
import unittest
from unittest.mock import patch
from . import test_model_archive as model_fixtures
from . import test_selection as selection_fixtures
from .restore_assets import restore


class RestoreTests(unittest.TestCase):
    def setUp(self):
        f=model_fixtures.AdapterTests();f.setUp();self.addCleanup(f.doCleanups);self.f=f
        s=selection_fixtures.SelectionTests();s.setUp();self.addCleanup(s.doCleanups);self.s=s
        self.archive,self.archive_ref=s.archive()
        self.root=f.f.root
        c=copy.deepcopy(f.contract)
        c['bindings']['checkpoint']={'status':'UNBOUND'}
        c['bindings']['selection']={'status':'UNBOUND'}
        (self.root/'data_manifest.json').write_bytes(s.manifest.read_bytes())
        from research.act_time_20261021.formal_contract import file_sha
        c['bindings']['data_manifest']={'path':'data_manifest.json',
            'sha256':file_sha(self.root/'data_manifest.json')}
        c['scientific_scope']={'fixture':True,'optimizer_updates':0}
        self.contract=self.root/'CONTRACT.json'
        self.contract.write_text(json.dumps(c))
        self.original=self.contract.read_bytes()
        # Preserve the real producer archive and receipt chain; alter only its
        # fixture selection reference, then bind the changed manifest bytes.
        model_path=self.root/c['bindings']['model_manifest']['path']
        m=json.loads(model_path.read_bytes());m['selection_sha256']=json.loads(s.manifest.read_bytes())['assets'][0]['sha256']
        model_path.write_text(json.dumps(m))
        from research.act_time_20261021.formal_contract import file_sha
        c['bindings']['model_manifest'].update(bytes=model_path.stat().st_size,sha256=file_sha(model_path))
        self.contract.write_text(json.dumps(c));self.original=self.contract.read_bytes()

    def run_restore(self,preflight_error=False,stop=None):
        import shutil
        def preflight(c,root,require_bound):
            if not require_bound:return ['checkpoint','selection']
            if preflight_error:raise ValueError('full preflight rejection fixture')
            self.assertEqual(c['bindings']['checkpoint']['status'],'BOUND')
            self.assertEqual(c['bindings']['selection']['status'],'BOUND')
            return []
        with patch('research.act_time_formal_archive_20261024.restore_assets.validate',side_effect=preflight),patch(
                'research.act_time_formal_archive_20261024.restore_assets.validate_model_manifest'):
            return restore(self.root,self.contract,self.archive,self.archive_ref,
                lambda ref,path:shutil.copyfile(self.root/'export/final5000.tar',path),stop or (lambda:None))

    def test_real_archive_bytes_restored_before_contract_publication(self):
        from .expected_contract import prediction
        expected=prediction(self.root,json.loads(self.contract.read_bytes()))
        self.assertFalse((self.root/'inputs/model/checkpoint.pt').exists())
        result=self.run_restore()
        self.assertEqual(result['contract_sha256'],expected['sha256'])
        self.assertEqual((self.root/'CONTRACT_RESTORED.json').stat().st_size,expected['bytes'])
        self.assertEqual(result['status'],'ASSETS_VERIFIED_NOT_NATIVE_QUALIFIED')
        self.assertEqual(self.contract.read_bytes(),self.original)
        self.assertEqual((self.root/'inputs/model/SELECTION_24_96.json').read_bytes(),self.s.raw)
        self.assertTrue((self.root/'inputs/model/checkpoint.pt').is_file())

    def test_prediction_rejects_changed_dataset_before_restoration(self):
        from .expected_contract import prediction
        (self.root/'data_manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'dataset manifest differs'):
            prediction(self.root,json.loads(self.contract.read_bytes()))
        self.assertFalse((self.root/'CONTRACT_RESTORED.json').exists())

    def test_full_preflight_rejection_never_publishes_bound_contract(self):
        with self.assertRaisesRegex(ValueError,'preflight rejection'):self.run_restore(True)
        self.assertFalse((self.root/'CONTRACT_RESTORED.json').exists())
        self.assertEqual(self.contract.read_bytes(),self.original)

    def test_stop_before_work_preserves_missing_assets(self):
        def stop():raise RuntimeError('STOP fixture')
        with self.assertRaisesRegex(RuntimeError,'STOP'):self.run_restore(stop=stop)
        self.assertFalse((self.root/'inputs/model/checkpoint.pt').exists())
        self.assertFalse((self.root/'inputs/model/SELECTION_24_96.json').exists())
