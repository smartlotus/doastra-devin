import hashlib
import io
import json
import tarfile
import unittest
from unittest.mock import Mock
from .reader import verify
OLD='e9894a63-1f6f-44a6-9a32-0d8b90b9581d'
NEW='d43a62a9-04d9-4fa3-8f17-40e1666c241b'


class ReaderTests(unittest.TestCase):
    def setUp(self):
        values={'FINAL_COMMITTED.json':dict(step=250,identity='original'),
                'RUN.json':dict(item={'id':'96_7101'},identity='original',training_contract_id='contract')}
        output=io.BytesIO();hashes={}
        with tarfile.open(fileobj=output,mode='w') as archive:
            for name,value in values.items():
                raw=json.dumps(value).encode();hashes[name]=hashlib.sha256(raw).hexdigest()
                info=tarfile.TarInfo(name);info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
            raw=b'fixture-weight-data'*2048;info=tarfile.TarInfo('g.pt');info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
        self.data=output.getvalue();digest=hashlib.sha256(self.data).hexdigest()
        self.ref=dict(file_id='original',bytes=len(self.data),sha256=digest)
        self.expected=dict(file_id='original',archive_bytes=len(self.data),archive_sha256=digest,metadata_sha256=hashes,
            producer_boot_id=OLD,step=250,model_id='96_7101',training_contract_id='contract')
        self.api=Mock()
        def stream(file_id,sha,size,sink):
            for offset in range(0,len(self.data),1024):sink.write(self.data[offset:offset+1024])
            return len(self.data)
        self.api.verify_bytes.side_effect=stream

    def test_full_stream_verifies_metadata_without_weights(self):
        result=verify(self.api,self.ref,self.expected,NEW)
        self.assertEqual(result['bytes'],len(self.data));self.assertEqual(result['weight_bytes_landed'],0)

    def test_forged_api_success_cannot_hide_corrupt_stream(self):
        self.data=self.data[:-1]+bytes([self.data[-1]^1])
        with self.assertRaises(ValueError):verify(self.api,self.ref,self.expected,NEW)

    def test_original_boot_or_stop_refuses_acceptance(self):
        with self.assertRaises(ValueError):verify(self.api,self.ref,self.expected,OLD)
        self.api.verify_bytes.assert_not_called()
        with self.assertRaises(RuntimeError):verify(self.api,self.ref,self.expected,NEW,lambda:True)
        self.api.verify_bytes.assert_not_called()

    def test_missing_or_invalid_boot_refuses_before_get(self):
        for boot in ('',None,'new'):
            with self.assertRaises(ValueError):verify(self.api,self.ref,self.expected,boot)
        self.api.verify_bytes.assert_not_called()

    def test_wrong_object_id_refuses_before_get(self):
        with self.assertRaises(ValueError):verify(self.api,dict(self.ref,file_id='other'),self.expected,NEW)
        self.api.verify_bytes.assert_not_called()
