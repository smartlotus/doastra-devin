import hashlib
import io
import tarfile
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from . import sparse_tar
from .sparse_tar import VerifiedParts,PrefixEnd,parts_from_listing

class SparseTests(unittest.TestCase):
    def fixture(self):
        output=io.BytesIO()
        with tarfile.open(fileobj=output,mode='w',format=tarfile.PAX_FORMAT) as archive:
            for name,raw in [('run/IDENTITY.json',b'{"fixture":true}'),('run/large.pt',b'x'*200000),('run/training/C1/FINAL.json',b'{"step":250}')]:
                row=tarfile.TarInfo(name);row.size=len(raw);archive.addfile(row,io.BytesIO(raw))
        raw=output.getvalue();size=8192;parts=[raw[i:i+size] for i in range(0,len(raw),size)]
        rows=[dict(file_id=str(i),bytes=len(p),sha256=hashlib.sha256(p).hexdigest()) for i,p in enumerate(parts)]
        calls=[]
        def fetch(row,sink):
            index=int(row['file_id']);calls.append(index);sink.write(parts[index]);return len(parts[index])
        return rows,fetch,calls,size
    def test_seek_skips_tensor_and_keeps_two_parts(self):
        rows,fetch,calls,size=self.fixture();stream=VerifiedParts(rows,fetch,part_bytes=size)
        with tarfile.open(fileobj=stream,mode='r:') as archive:
            a=archive.next();self.assertEqual(archive.extractfile(a).read(),b'{"fixture":true}')
            self.assertEqual(archive.next().name,'run/large.pt')
            final=archive.next();self.assertEqual(archive.extractfile(final).read(),b'{"step":250}')
        self.assertLessEqual(len(calls),3);self.assertLessEqual(stream.peak_cache_parts,2)
        self.assertLess(len(calls),len(rows)//2)
    def test_tamper_and_tail_refused(self):
        rows,fetch,calls,size=self.fixture();rows[0]['sha256']='0'*64
        with self.assertRaises(ValueError):VerifiedParts(rows,fetch,part_bytes=size).read(1)
        rows,fetch,calls,size=self.fixture();stream=VerifiedParts(rows[:1],fetch,part_bytes=size)
        stream.seek(size)
        with self.assertRaises(PrefixEnd):stream.read(1)
    def test_listing_incomplete_refused(self):
        with self.assertRaises(ValueError):parts_from_listing(dict(complete=False,files=[]))
    def test_extraction_binds_identity_and_stops_before_c1_tensor(self):
        output=io.BytesIO()
        identity=dict(endpoint=sparse_tar.ENDPOINT,contract_sha256=sparse_tar.CONTRACT)
        with tarfile.open(fileobj=output,mode='w') as archive:
            for name,body in [('run/IDENTITY.json',json.dumps(identity).encode()),
                              ('run/training/C1/FINAL.json',b'{"step":250}'),
                              ('run/training/C1/step0025.pt',b'x'*20000)]:
                info=tarfile.TarInfo(name);info.size=len(body);archive.addfile(info,io.BytesIO(body))
        raw=output.getvalue();rows=[dict(file_id='fixture',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())]
        def fetch(row,sink):sink.write(raw);return len(raw)
        root=Path(__file__).resolve().parents[4]
        with tempfile.TemporaryDirectory(dir=root/'reports/mx_kaggle_20261026/private_exchange001/launch008_result001') as directory:
            base=Path(directory);listing=base/'listing.json';listing.write_text('{}')
            with patch.object(sparse_tar,'parts_from_listing',return_value=rows):
                receipt=sparse_tar.extract_metadata(listing,base/'output',fetch)
            self.assertEqual(receipt['identity'],identity)
            self.assertEqual(receipt['stop'],'STOPPED_BEFORE_C1_TENSORS_METADATA_PREFIX_ONLY')
            self.assertFalse(receipt['whole_archive_sha_verified'])
            self.assertEqual(len(receipt['members']),2)

if __name__=='__main__':unittest.main()
