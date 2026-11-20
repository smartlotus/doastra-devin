import shutil
import unittest
from research.mx_formal_archive_20261024 import test_final_archive as fixtures
from .model_archive import restore, validate, download_source, restore_missing


class AdapterTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ArchiveTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.f = fixture
        self.contract = dict(seed=7101,dose=96,final_step=5000,optimizer_updates=0,
            model_identity=fixture.source['checkpoint_identity'],bindings={})
        for name,key in [('model_manifest','manifest'),('model_provider_ref','provider'),
                         ('final_receipt','receipt'),('checkpoint','checkpoint')]:
            self.contract['bindings'][name] = dict(status='BOUND',**fixture.source[key])

    def test_original_producer_roundtrip_via_act_time_bindings(self):
        result = restore(self.f.root,self.contract,self.f.ref,
            lambda ref,path:shutil.copyfile(self.f.root/'export/final5000.tar',path),self.f.root/'act_restore')
        self.assertEqual(result['step'],5000)
        self.assertTrue((self.f.root/'restored/checkpoint.pt').exists())

    def test_training_scope_rejected(self):
        self.contract['optimizer_updates']=1
        with self.assertRaises(ValueError):validate(self.f.root,self.contract)

    def test_missing_checkpoint_uses_expected_identity_without_claiming_bound(self):
        self.contract['bindings']['checkpoint']={'status':'UNBOUND'}
        source=download_source(self.f.root,self.contract)
        self.assertEqual(source['checkpoint']['sha256'],self.f.source['checkpoint']['sha256'])
        self.assertEqual(self.contract['bindings']['checkpoint'],{'status':'UNBOUND'})
        ref,receipt=restore_missing(self.f.root,self.contract,
            lambda ref,path:shutil.copyfile(self.f.root/'export/final5000.tar',path),self.f.root/'missing_restore')
        self.assertTrue((self.f.root/ref['path']).is_file())
        self.assertEqual(receipt['checkpoint_sha256'],ref['sha256'])
        self.assertEqual(self.contract['bindings']['checkpoint']['status'],'UNBOUND')

    def test_missing_checkpoint_rejects_forged_metadata_before_download(self):
        self.contract['bindings']['checkpoint']={'status':'UNBOUND'}
        self.contract['model_identity']='0'*64
        with self.assertRaises(ValueError):
            restore_missing(self.f.root,self.contract,lambda *a:self.fail('No GET'),self.f.root/'missing_restore')

    def test_foreign_identity_rejected(self):
        self.contract['model_identity']='0'*64
        with self.assertRaises(ValueError):validate(self.f.root,self.contract)

    def test_corrupt_archive_never_installs(self):
        with self.assertRaises(ValueError):
            restore(self.f.root,self.contract,self.f.ref,lambda ref,path:path.write_bytes(b'corrupt'),self.f.root/'act_restore')
        self.assertFalse((self.f.root/'restored/checkpoint.pt').exists())
