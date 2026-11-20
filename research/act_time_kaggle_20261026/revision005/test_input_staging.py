import json
import time
import unittest
import uuid
from unittest.mock import patch
from research.act_time_kaggle_20261026.revision005 import input_staging as s


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.root=s.host.ROOT/'reports/act_time_kaggle_20261026/revision005/staging_fixtures'/uuid.uuid4().hex
        (self.root/'source').mkdir(parents=True)
        self.private=self.root/'synthetic_private_receipt.json'
        self.proof=dict(version=1,private=True,full_byte_readback_verified=True,
                        expires_at_epoch=time.time()+3600,files={'access.json':dict(sha256='1'*64,bytes=100)})
        self.private.write_text(json.dumps(self.proof))
        (self.root/'source/READBACK.json').write_text(json.dumps(dict(version=1,private=True,
            full_byte_readback_verified=True,files={'source_bundle.json':dict(sha256=s.SOURCE_SHA,bytes=200)})))
        self.addCleanup(patch.stopall)
        patch.object(s,'STATE',self.root).start()
        patch.object(s,'PRIVATE_RECEIPT',self.private).start()
        patch.object(s,'PRIVATE_RECEIPT_SHA',s.engine.file_sha(self.private)).start()
    def test_pinned_packet_source(self):
        self.assertEqual(s.host.check(s.host.BASE)['source_sha256'],s.SOURCE_SHA)
    def test_pinned_prior_proof_and_current_private_index(self):
        with patch.object(s.engine,'metadata',return_value=dict(private=True,version=1)),patch.object(s.engine,'indexed_files',return_value={'access.json':100}):
            result=s.admission(object())
        self.assertEqual(s.engine.read(result['admission'])['schema'],'acttime.cpu005.private-input-readback.v1')
    def test_receipt_drift_fails_before_provider(self):
        self.private.write_text('{}')
        with patch.object(s.engine,'metadata') as call:
            with self.assertRaises(ValueError):s.admission(object())
        call.assert_not_called()
    def test_changed_provider_version_rejected(self):
        with patch.object(s.engine,'metadata',return_value=dict(private=True,version=2)):
            with self.assertRaises(ValueError):s.admission(object())


if __name__=='__main__':unittest.main()
