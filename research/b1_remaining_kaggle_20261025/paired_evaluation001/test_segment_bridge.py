from copy import deepcopy
import unittest
from research.b1_remaining_kaggle_20261025.paired_evaluation001.segment_bridge import validate_final,ITEM

class Rejections(unittest.TestCase):
    def setUp(self):
        self.receipt=dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
            tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',provider_artifact_verified=True,
            unit=dict(model=ITEM,end_step=10000),cumulative_model_step=10000,archive_sha256='a'*64,
            provider=dict(kernel_id=140907359,version=1))
        self.binding=dict(index=10,unit_id='dose30_seed886102/step10000',sha256='a'*64,original_provider=self.receipt['provider'])
    def test_exact_final(self):self.assertIs(validate_final(self.receipt,self.binding),self.receipt)
    def test_reject_nonfinal_or_wrong_model(self):
        for change in [dict(end_step=9000),dict(model=dict(id='dose120_seed886102',dose=120,seed=886102))]:
            r=deepcopy(self.receipt);r['unit'].update(change)
            with self.assertRaises(ValueError):validate_final(r,self.binding)
    def test_unknown_provider_or_unaccepted_source(self):
        for change in [dict(provider=dict(kernel_id=1,version=1)),dict(provider_artifact_verified=False),dict(archive_sha256='b'*64)]:
            r=deepcopy(self.receipt);r.update(change)
            with self.assertRaises(ValueError):validate_final(r,self.binding)

if __name__=='__main__':unittest.main()
