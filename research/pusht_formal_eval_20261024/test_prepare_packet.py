import tempfile
from pathlib import Path
import unittest
from .assemble import ROOT
from .prepare_packet import archive_checked, snapshot, prepare, validate_downloads, validate_environments, TRAINING_SHA, NATIVE_SHA


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'source';self.source.mkdir()
        (self.source/'code.py').write_bytes(b'VALUE = 3\n')

    def test_exact_archive_roundtrip(self):
        inventory=snapshot(self.source)
        archive_checked(self.source,inventory,self.root/'source.tar',self.root/'cold')
        self.assertEqual(snapshot(self.root/'cold'),inventory)

    def test_mutated_source_refused_before_archive(self):
        inventory=snapshot(self.source);(self.source/'code.py').write_bytes(b'VALUE = 4\n')
        with self.assertRaisesRegex(ValueError,'changed after admission'):
            archive_checked(self.source,inventory,self.root/'source.tar',self.root/'cold')
        self.assertFalse((self.root/'source.tar').exists())

    def test_private_state_refused(self):
        (self.source/'private').mkdir();(self.source/'private/access.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Runtime state'):
            snapshot(self.source)

    def test_unassembled_source_never_gets_prepared_receipt(self):
        with self.assertRaises(FileNotFoundError):
            prepare(self.source,self.root/'packet')
        self.assertFalse((self.root/'packet').exists())

    def test_output_inside_source_refused(self):
        with self.assertRaisesRegex(ValueError,'Separate source'):
            prepare(self.source,self.source/'packet')

    def test_preexisting_download_and_extra_download_refused(self):
        row=dict(path='backbone.pth',bytes=1,sha256='1'*64)
        download=dict(asset=row,provider=dict(bytes=1,sha256='1'*64))
        validate_downloads(self.source,[download],row)
        with self.assertRaises(ValueError):validate_downloads(self.source,[download,download],row)
        (self.source/'backbone.pth').write_bytes(b'x')
        with self.assertRaises(FileExistsError):validate_downloads(self.source,[download],row)

    def test_foreign_native_reference_refused(self):
        plan=dict(training_environment=dict(sha256=TRAINING_SHA,bytes=4531578880),
                  native_environment=dict(sha256=NATIVE_SHA,bytes=34088960))
        validate_environments(plan,dict(sha256=NATIVE_SHA))
        plan['native_environment']['sha256']='0'*64
        with self.assertRaises(ValueError):validate_environments(plan,dict(sha256=NATIVE_SHA))


if __name__=='__main__':unittest.main()
