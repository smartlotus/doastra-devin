import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from .diagnostic_evidence import verify_persistence,sha

ROOT=Path(__file__).resolve().parents[4]


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='b1_receipt_test_',dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.directory=self.base/'model_offline16';self.directory.mkdir()
        self.names=['RESULT.json']+[f'FRAME_{i:02d}_RESULT.json' for i in range(16)]
        for name in self.names:(self.directory/name).write_text(json.dumps({'name':name}))
        self.archive=self.base/'original.tar';self.pack()

    def pack(self,duplicate=False,changed=False):
        with tarfile.open(self.archive,'w') as out:
            for name in self.names:
                raw=(self.directory/name).read_bytes()
                if changed and name=='RESULT.json':raw=b'x'*len(raw)
                item=tarfile.TarInfo('offline_prefix/'+name);item.size=len(raw);out.addfile(item,io.BytesIO(raw))
                if duplicate and name=='RESULT.json':out.addfile(item,io.BytesIO(raw))
        self.receipt=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture-provider-object',
                          sha256=sha(self.archive),bytes=self.archive.stat().st_size)
        self.save_receipt()

    def save_receipt(self):
        (self.directory/'PROVIDER_RECEIPT.json').write_text(json.dumps(self.receipt))
        self.ref=dict(provider_receipt_sha256=sha(self.directory/'PROVIDER_RECEIPT.json'),persistence_kind='ARCHIVE_MEMBER',
                      archive_path='original.tar',archive_prefix='offline_prefix')

    def check(self):verify_persistence(self.base,self.directory,self.ref)

    def test_archive_receipt_passes_without_relabeling(self):self.check()

    def test_archive_receipt_cannot_be_direct_result(self):
        self.ref['persistence_kind']='DIRECT_RESULT'
        with self.assertRaisesRegex(ValueError,'Direct provider'):self.check()

    def test_archive_mutation_rejected(self):
        with self.archive.open('ab') as out:out.write(b'changed')
        with self.assertRaisesRegex(ValueError,'archive bytes'):self.check()

    def test_different_or_duplicate_member_rejected_even_with_matching_receipt(self):
        for duplicate,changed in [(True,False),(False,True)]:
            with self.subTest(duplicate=duplicate):
                self.pack(duplicate,changed)
                with self.assertRaises(ValueError):self.check()

    def test_missing_row_wrong_tier_and_unsafe_path_rejected(self):
        self.receipt['tier']='UNVERIFIED';self.save_receipt()
        with self.assertRaisesRegex(ValueError,'Actual provider'):self.check()
        self.pack();self.ref['archive_path']='../outside.tar'
        with self.assertRaises(ValueError):self.check()
        self.ref['archive_path']='original.tar';(self.directory/'FRAME_15_RESULT.json').unlink()
        with self.assertRaises(FileNotFoundError):self.check()


if __name__=='__main__':unittest.main()
