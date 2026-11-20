import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from . import launch,root_setup,observer

class Launch005(unittest.TestCase):
    def setUp(self):
        home=launch.ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch005/tests'
        home.mkdir(parents=True,exist_ok=True)
        self.base=Path(tempfile.mkdtemp(dir=home))
    def config(self):
        c=launch.read(launch.HERE/'SETTINGS_TEMPLATE.json')
        c.update(kernel_ref='lotus30/mx-test-no-submit',nonce='fixture',logical_base='/mx/fixture',
            bootstrap_path='/kaggle/input/datasets/lotus30/fixture/access.json',bootstrap_sha256='a'*64,
            private_input_receipt=dict(private=True,version=1,full_byte_readback_verified=True,ref='lotus30/fixture',
                sha256='a'*64,expires_at_epoch=time.time()+3600))
        return c
    def test_real_source_and_pending_admission_freeze(self):
        c=self.config();p=self.base/'settings.json';launch.write(p,c)
        launch.freeze(p,launch.sha(p),self.base/'frozen')
        v=launch.read(self.base/'frozen/CONFIG.json')
        self.assertFalse(v['provider_allocated']);self.assertEqual(v['total_seconds'],4800)
        self.assertEqual(v['job_sha256'],'49786d157ae7a2ce949f64824545e6060428a7dda2f6df7c7f025a23cccf1472')
        import nbformat
        nbformat.validate(nbformat.from_dict(launch.read(self.base/'frozen/notebook.ipynb')))
    def test_fabricated_allocation_rejected(self):
        c=self.config();c['provider_allocated']=True;p=self.base/'settings.json';launch.write(p,c)
        with self.assertRaisesRegex(ValueError,'admission pending'):launch.freeze(p,launch.sha(p),self.base/'frozen')
    def test_offline_registration_actual_bindings_and_no_repeat(self):
        out=root_setup.prepare(self.base/'owner','lotus30/mx-test-no-submit')
        r=launch.read(out/'REGISTRATION.json')
        self.assertEqual(r['model_manifest_sha256'],launch.sha(root_setup.COLD/'inputs/model/MODEL_MANIFEST.json'))
        self.assertTrue(r['owner_private_active_path'].startswith('.runtime/mx_formal_v1/private/launch005/'))
        self.assertEqual(launch.read(out/'PREPARED.json')['provider_calls'],0)
        with self.assertRaises(FileExistsError):root_setup.prepare(out,'lotus30/mx-test-no-submit')
    def test_exact_source_version_and_sanitization(self):
        nb=launch.notebook({'job_path':'fixture','job_sha256':'a'*64,'not_after_epoch':1})
        s=dict(kernel_id=1,version=1,ref='lotus30/fixture')
        item=dict(metadata=dict(id=1,currentVersionNumber=1,ref='/code/lotus30/fixture'),blob={'source':json.dumps(nb)})
        view=dict(before=item,after=copy.deepcopy(item));observer.verify(view,s,nb)
        view['after']['metadata']['currentVersionNumber']=2
        with self.assertRaisesRegex(ValueError,'source/version'):observer.verify(view,s,nb)
        self.assertEqual(observer.markers({'data':'untrusted plain log\n{"access_token":"synthetic"}'}),[])
        self.assertEqual(len(observer.markers({'data':'{"mx_boundary_request_id":"r1"}'})),1)

if __name__=='__main__':unittest.main()
