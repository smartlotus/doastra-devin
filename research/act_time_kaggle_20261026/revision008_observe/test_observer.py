import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from . import observer as o

class ObserverTests(unittest.TestCase):
    def test_actual_frozen_submission_binding_read_only(self):
        b=o.binding();self.assertEqual(b['submission']['kernel_id'],140913225)
        self.assertEqual(b['notebook_sha256'],o.NOTEBOOK_SHA)
    def test_low_frequency_bound(self):
        self.assertEqual([o.delay(i) for i in range(6)],[60,120,180,180,180,180])
    def test_stop_exact_identity_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);host=root/'.runtime/act_time_kaggle_20261026/prospective006_host';host.mkdir(parents=True)
            global_path=root/'global.json';bound=dict(submission=dict(kernel_id=140913225),config_sha256='a'*64)
            o.write(host/'CLAIM.json',dict(nonce=o.NONCE));o.write(global_path,dict(nonce=o.NONCE,config_sha256='a'*64,private=str(host)))
            proof=dict(provider_status='CANCEL_ACKNOWLEDGED',source_ast_verified=True,nonce=o.NONCE,kernel_id=140913225,version=1,notebook_sha256=o.NOTEBOOK_SHA)
            with patch.object(o,'ROOT',root),patch.object(o,'HOST',host):
                with self.assertRaises(ValueError):o.stop_host(dict(proof,nonce='foreign'),bound,host,global_path)
                with self.assertRaises(ValueError):o.stop_host(dict(proof,provider_status='RUNNING'),bound,host,global_path)
                self.assertFalse((host/'STOP').exists())
                self.assertEqual(o.stop_host(proof,bound,host,global_path),'EXACT_HOST_STOP_REQUESTED')
                original=(host/'STOP').read_bytes()
                self.assertEqual(o.stop_host(proof,bound,host,global_path),'EXISTING_STOP_PRESERVED')
                self.assertEqual((host/'STOP').read_bytes(),original)
    def test_foreign_kernel_before_source_rejected(self):
        with self.assertRaises(ValueError):o.source_verified(dict(metadata=dict(id=1)),dict(submission=dict(kernel_id=140913225,version=1,ref=o.REF)))
    def test_output_whitelist(self):
        self.assertEqual(set(o.OUTPUTS),{'ACTTIME_BOOTSTRAP007_RESULT.json','ACTTIME_PROSPECTIVE006_RESULT.json'})

if __name__=='__main__':unittest.main()
