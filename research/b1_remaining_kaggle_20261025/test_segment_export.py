import copy
import tempfile
import unittest
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read
from .segment_export import export_committed, read_committed
from .segment_schedule import build


class ExportTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]
        contract=read(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        prefix=read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
        unit=build(contract,prefix)['units'][0]
        self.receipt=dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
            tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',unit=unit,
            runtime_revision_sha256='a'*64,archive_sha256='b'*64,capsule_sha256='c'*64,
            capsule_bytes=123,archive_bytes=456,provider_artifact_verified=True,
            successor_admitted=False,provider={'kernel_id':1,'version':1})
        self.tmp=tempfile.TemporaryDirectory(dir=root/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'COMMITTED.json'

    def test_export_is_local_immutable_and_reopenable(self):
        value=export_committed(self.path,receipt=self.receipt,source_acceptance_sha256='d'*64)
        self.assertFalse(value['formal_result']);self.assertEqual(read_committed(self.path),value)
        with self.assertRaises(FileExistsError):
            export_committed(self.path,receipt=self.receipt,source_acceptance_sha256='d'*64)

    def test_unaccepted_receipt_is_rejected(self):
        bad=copy.deepcopy(self.receipt);bad['provider_artifact_verified']=False
        with self.assertRaisesRegex(ValueError,'accepted provider'):
            export_committed(self.path,receipt=bad,source_acceptance_sha256='d'*64)

    def test_generation_tampering_is_rejected(self):
        export_committed(self.path,receipt=self.receipt,source_acceptance_sha256='d'*64)
        value=read_committed(self.path);value['generation']='b1segment-'+'e'*64
        from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
        atomic(self.path,value,replace=True)
        with self.assertRaisesRegex(ValueError,'generation differs'):
            read_committed(self.path)


if __name__=='__main__':unittest.main()
