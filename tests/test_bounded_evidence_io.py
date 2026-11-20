"""Isolated CPU failure injection for bounded evidence replacement."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from research.bounded_evidence_io import write_json

ROOT=Path(__file__).resolve().parents[1]


class EvidenceIOTests(unittest.TestCase):
    def setUp(self):
        folder=ROOT/'.runtime/evidence_io_fixtures';folder.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=folder);self.folder=Path(self.temp.name);self.path=self.folder/'state.json'

    def tearDown(self):
        self.assertIn((ROOT/'.runtime/evidence_io_fixtures').resolve(),self.folder.resolve().parents)
        self.temp.cleanup()

    def test_transient_sharing_retries_same_payload_not_caller_work(self):
        if os.name!='nt':self.skipTest('Windows retry rule')
        write_json(self.path,{'old':True});attempts=[];caller_work=[1]
        def sharing(source,target):
            attempts.append((source,source.read_bytes()))
            if len(attempts)<3:
                error=PermissionError('injected sharing');error.winerror=32;raise error
            os.replace(source,target)
        receipt=write_json(self.path,{'completed_model_call':1},replace=True,replace_call=sharing,sleep=lambda _:None)
        self.assertEqual(receipt['attempts'],3);self.assertEqual(caller_work,[1])
        self.assertEqual(len({p for p,_ in attempts}),1);self.assertEqual(len({v for _,v in attempts}),1)
        self.assertEqual(json.loads(self.path.read_text(encoding='utf8')),{'completed_model_call':1})

    def test_permanent_share_failure_is_bounded_and_old_target_retained(self):
        if os.name!='nt':self.skipTest('Windows retry rule')
        write_json(self.path,{'old':True});clock=[0.]
        def denied(*_):
            error=PermissionError('injected access');error.winerror=5;raise error
        def wait(value):clock[0]+=value
        with self.assertRaises(TimeoutError):
            write_json(self.path,{'new':True},replace=True,timeout_s=.1,sleep=wait,clock=lambda:clock[0],replace_call=denied)
        self.assertEqual(json.loads(self.path.read_text(encoding='utf8')),{'old':True})
        temps=list(self.folder.glob('*.tmp'));self.assertEqual(len(temps),1)
        self.assertEqual(json.loads(temps[0].read_text(encoding='utf8')),{'new':True})
        self.assertLessEqual(clock[0],.100001)

    def test_unrelated_filesystem_error_not_retried(self):
        calls=[]
        def failure(*args):calls.append(args);raise OSError('different disk error')
        with self.assertRaises(OSError):write_json(self.path,{'x':1},replace=True,replace_call=failure)
        self.assertEqual(len(calls),1)

    def test_exclusive_creation_never_overwrites_and_unicode_is_utf8(self):
        value={'text':'\u8bc1\u636e'};write_json(self.path,value)
        with self.assertRaises(FileExistsError):write_json(self.path,{'overwrite':True})
        self.assertEqual(json.loads(self.path.read_text(encoding='utf8')),value)

    def test_nonfinite_or_unbounded_retry_fails_before_file_mutation(self):
        with self.assertRaises(ValueError):write_json(self.path,{'x':float('nan')})
        with self.assertRaises(ValueError):write_json(self.path,{},replace=True,timeout_s=6)
        self.assertFalse(self.path.exists())


if __name__=='__main__':unittest.main()
