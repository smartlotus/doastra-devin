import hashlib
from pathlib import Path
import tempfile
import unittest
from .recovery_worker import verify_import_bytes


class Tests(unittest.TestCase):
    def test_imported_files_remain_bound_even_if_receipt_and_object_replaced(self):
        root=Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=root/'.runtime') as directory:
            paths=[Path(directory)/n for n in ('COMMITTED.json','capsule.pt','RUN.json')]
            originals=[b'original receipt',b'original full state',b'original run']
            def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p,data in zip(paths,originals):p.write_bytes(data)
            proof=dict(original_metadata_sha256={'FINAL_COMMITTED.json':sha(paths[0]),'RUN.json':sha(paths[2])},original_checkpoint_sha256=sha(paths[1]))
            verify_import_bytes(*paths,proof,sha)
            for changed in ((0,),(1,),(2,),(0,1)):
                for index in changed:paths[index].write_bytes(b'different valid-identity fixture')
                with self.assertRaises(ValueError):verify_import_bytes(*paths,proof,sha)
                for p,data in zip(paths,originals):p.write_bytes(data)


if __name__=='__main__':unittest.main()
