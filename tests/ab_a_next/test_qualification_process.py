"""Real disposable OS processes; CPU-only fixtures, no model/native imports."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
p=importlib.import_module('qualification_process')

ENTRY='''import os,time
def execute(payload,directory):
    if payload.get('fail'):raise ValueError('prospective fixture failure')
    if payload.get('sleep'):time.sleep(payload['sleep'])
    return dict(value=payload['value']+1,pid=os.getpid(),fixture_only=True,native_calls=0)
'''


class ProcessTests(unittest.TestCase):
    def setUp(self):
        local=TASK/'.ops/local';local.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='process-fixture-',dir=local);self.root=Path(self.temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(TASK.resolve()))
        self.source=self.root/'source';self.source.mkdir()
        (self.source/'qualification_process.py').write_bytes(Path(p.__file__).read_bytes())
        self.entry=self.source/'fixture_child.py';self.entry.write_text(ENTRY,encoding='utf-8')

    def tearDown(self):
        self.assertTrue(self.root.is_relative_to((TASK/'.ops/local').resolve()));self.temp.cleanup()

    def run_child(self,name,payload,**updates):
        args=dict(python=sys.executable,environment=dict(os.environ),source_root=self.source,entry_module='fixture_child',
            source_sha256=p.sha(self.entry),payload=payload,directory=self.root/name,cwd=self.root,deadline=time.monotonic()+15)
        args.update(updates);return p.spawn(**args)

    def test_actual_start_and_resume_have_distinct_os_gates_and_no_replay(self):
        first=self.run_child('start',{'value':0});second=self.run_child('resume',{'value':first['payload']['value']})
        self.assertEqual(second['payload']['value'],2)
        self.assertNotEqual((first['identity']['pid'],first['identity']['os_creation_identity']),
                            (second['identity']['pid'],second['identity']['os_creation_identity']))
        for name in ('start','resume'):
            gate=p.read(self.root/name/'OS_VERIFIED.json');returned=p.read(self.root/name/'RETURN.json')
            self.assertEqual(gate['status'],'OS_PROCESS_SOURCE_VERIFIED');self.assertEqual(returned['returncode'],0)
            self.assertFalse(returned['forced_exit'])
        with self.assertRaises(FileExistsError):self.run_child('start',{'value':0})

    def test_changed_entry_refuses_before_process_or_directory_creation(self):
        digest=p.sha(self.entry);self.entry.write_text(ENTRY+'\n# changed source\n',encoding='utf-8')
        with self.assertRaises(ValueError):self.run_child('changed',{'value':0},source_sha256=digest)
        self.assertFalse((self.root/'changed').exists())

    def test_child_failure_retains_gate_result_return_and_does_not_retry(self):
        with self.assertRaises(ValueError):self.run_child('failure',{'value':0,'fail':True})
        result=p.read(self.root/'failure/RESULT.json');returned=p.read(self.root/'failure/RETURN.json')
        self.assertEqual(result['status'],'CHILD_FAILED');self.assertFalse(result['automatic_replay'])
        self.assertNotEqual(returned['returncode'],0);self.assertFalse(returned['forced_exit'])
        with self.assertRaises(FileExistsError):self.run_child('failure',{'value':0})

    def test_owned_timeout_retains_forced_exit_and_requests_safe_stop_first(self):
        stopped=[]
        with self.assertRaises(Exception):self.run_child('timeout',{'value':0,'sleep':25},
            deadline=time.monotonic()+2,stop_request=lambda:stopped.append('scope'))
        self.assertEqual(stopped,['scope'])
        self.assertTrue(p.read(self.root/'timeout/RETURN.json')['forced_exit'])
        self.assertTrue((self.root/'timeout/SAFE_STOP_REQUESTED.json').exists())


if __name__=='__main__':unittest.main()
