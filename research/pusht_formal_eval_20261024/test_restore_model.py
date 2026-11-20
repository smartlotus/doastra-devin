"""Actual producer archive -> cold consumer restore, using synthetic tensors."""
import shutil
from .test_models import ModelConsumerTests
from .restore_model import restore


class RestoreTests(ModelConsumerTests):
    def invoke(self,get):
        return restore(self.root,'restored',self.root/self.bindings['model_manifest']['path'],
            self.root/self.bindings['model_provider_ref']['path'],
            {k:self.bindings[k]['path'] for k in ('data_manifest','config','backbone')},
            self.training,'24_7101',get)

    def test_cold_original_restore_and_no_replay(self):
        calls=[]
        def get(ref,path):
            calls.append(ref['file_id'])
            shutil.copyfile(self.root/self.bindings['final_archive']['path'],path)
        bindings=self.invoke(get)
        self.assertEqual(bindings['checkpoint']['sha256'],self.bindings['checkpoint']['sha256'])
        self.assertTrue((self.root/'restored/RESTORED.json').exists())
        with self.assertRaises(FileExistsError):self.invoke(get)
        self.assertEqual(len(calls),1)

    def test_corrupt_download_keeps_intent_without_acceptance(self):
        with self.assertRaisesRegex(ValueError,'Downloaded final archive differs'):
            self.invoke(lambda ref,path:path.write_bytes(b'corrupt'))
        self.assertTrue((self.root/'restored/RESTORE_INTENT.json').exists())
        self.assertFalse((self.root/'restored/RESTORED.json').exists())
