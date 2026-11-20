import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
from . import dispatch as d
from . import transport as t

FIXTURES=d.ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/cpu_dispatch001/fixtures'

class DispatchTests(unittest.TestCase):
    def setUp(self):
        FIXTURES.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=FIXTURES)
        self.base=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_actual_request_budget_cpu_and_exact_inputs(self):
        v=d.request_values()
        self.assertEqual(v['session_timeout_seconds'],1200)
        self.assertTrue(v['is_private'])
        self.assertFalse(any(v[k] for k in ('enable_gpu','enable_tpu','enable_internet')))
        self.assertEqual(v['dataset_data_sources'],d.INPUTS+[d.DATASET+'/1'])
        self.assertEqual(d.hashlib.sha256(v['text'].encode()).hexdigest(),d.NOTEBOOK_SHA)
    def test_frozen_budget_and_privacy_rejected(self):
        p=d.frozen()
        for key,value in [('wall_seconds',1201),('private',False),('gpu',True),('expected_forward_calls',2)]:
            bad=copy.deepcopy(p);bad[key]=value
            with patch.object(d,'read',return_value=bad),self.assertRaises(ValueError):d.frozen()
    def test_submit_repeat_rejected_before_provider(self):
        (self.base/'submit').mkdir();api=Mock()
        with patch.object(d,'BASE',self.base),self.assertRaises(FileExistsError):d.submit(api)
        self.assertEqual(api.mock_calls,[])
    def test_unknown_create_cannot_replay(self):
        packet=self.base/'packet';packet.mkdir();(packet/'PACKET.json').write_text('{}')
        operation=self.base/'operation';api=Mock();api.dataset_create_new.side_effect=TimeoutError()
        v=dict(packet_id='fixture',dataset_ref=d.DATASET)
        with patch.object(t,'validate',return_value=v):
            with self.assertRaises(TimeoutError):t.create_once(packet,operation,api)
            with self.assertRaises(FileExistsError):t.create_once(packet,operation,api)
        self.assertEqual(api.dataset_create_new.call_count,1)
        self.assertTrue((operation/'INTENT.json').exists())
    def test_wrong_identity_rejected_before_upload(self):
        (self.base/'PACKET.json').write_text('{"schema":"b1.predecessor-input.v1"}')
        with self.assertRaises(ValueError):d.validate_packet(self.base)
    def test_actual_expanded_runtime_index_accepts_only_original_five_members(self):
        receipt=d.read(d.ROOT/'reports/act_eval_resume_20261024/cpu_runtime001_evidence/INPUT_READBACK.json')
        expected={name:item['bytes'] for name,item in receipt['files'].items()}
        self.assertEqual(len(expected),5)
        self.assertEqual(d.validate_cpu_index(expected),expected)
        for bad in ({'act_exact_python31316_input001.zip':100},dict(list(expected.items())[1:]),
                    dict(expected,unexpected=1),{k:v+1 for k,v in expected.items()}):
            with self.assertRaises(ValueError):d.validate_cpu_index(bad)

    def test_response_slug_reconciliation_retains_exact_version_and_owner(self):
        response=dict(kernelId=140936717,versionNumber=1,ref='/code/lotus30/b1-final10000-cpu-inference-export001')
        self.assertEqual(d.assigned_identity(response),dict(kernel_id=140936717,version=1,ref='lotus30/b1-final10000-cpu-inference-export001'))
        for changes in (dict(kernelId=None),dict(versionNumber=2),dict(ref='/code/foreign/task')):
            with self.assertRaises(ValueError):d.assigned_identity(dict(response,**changes))

if __name__=='__main__':unittest.main()
