from pathlib import Path
import tempfile,unittest
from unittest.mock import Mock
from types import SimpleNamespace
from .student_sequence import reserve_tuple
from .student_result import sha,read

ROOT=Path(__file__).resolve().parents[2]


class ReservationTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup);self.base=Path(tmp.name)
        self.response=Mock();self.response.json.return_value={'files':[]}
        self.objects=SimpleNamespace(parent='original_b1_parent',api=Mock(),put=Mock())
        self.objects.api.request.return_value=self.response
        self.boundary=SimpleNamespace(base=self.base,inflight=False,closeout_only=False,ensure=Mock(),controlled=SimpleNamespace(objects=self.objects))
        self.binding={'model':{'model_sha256':'a'*64},'contract_sha256':'b'*64}
        def receipt(path,generation,cap):return dict(file_id='fixture',sha256=sha(path),bytes=path.stat().st_size,
            generation=generation,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        self.objects.put.side_effect=receipt

    def test_provider_marker_precedes_native_and_same_base_cannot_reopen(self):
        proof=reserve_tuple(self.base,self.binding,self.boundary)
        self.assertEqual(proof['sha256'],sha(self.base/'STUDENT_DISPATCH.json'))
        self.assertEqual(read(self.base/'STUDENT_DISPATCH.json')['state'],'RESERVED_NOT_OPENED')
        self.assertFalse((self.base/'native').exists())
        with self.assertRaises(FileExistsError):reserve_tuple(self.base,self.binding,self.boundary)
        self.assertEqual(self.objects.put.call_count,1)

    def test_existing_provider_marker_never_replayed(self):
        self.response.json.return_value={'files':[{'id':'existing','name':'existing-marker'}]}
        with self.assertRaisesRegex(ValueError,'reconciliation'):reserve_tuple(self.base,self.binding,self.boundary)
        self.objects.put.assert_not_called();self.assertTrue((self.base/'EXISTING_STUDENT_TUPLE.json').exists())

    def test_incomplete_search_and_uncertain_put_are_not_retried(self):
        self.response.json.return_value={'files':[],'incompleteSearch':True}
        with self.assertRaisesRegex(ValueError,'incomplete'):reserve_tuple(self.base,self.binding,self.boundary)
        self.objects.put.assert_not_called()
        self.response.json.return_value={'files':[]};self.objects.put.side_effect=TimeoutError('fixture uncertain put')
        with self.assertRaises(TimeoutError):reserve_tuple(self.base,self.binding,self.boundary)
        self.assertFalse((self.base/'STUDENT_DISPATCH_PROVIDER.json').exists())
        with self.assertRaises(FileExistsError):reserve_tuple(self.base,self.binding,self.boundary)
        self.assertEqual(self.objects.put.call_count,1)


if __name__=='__main__':unittest.main()
