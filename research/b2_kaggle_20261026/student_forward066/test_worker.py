"""Synthetic execution counterexamples only; no torch or model construction."""
import copy
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import time
import worker as w
import numpy as np

class FakeMemory:
    def commit(self,a): pass
    def channel(self): return np.zeros(3,dtype=np.float32)
class FakeStudent:
    def __init__(self): self.memory=FakeMemory();self.calls=0
    def reset(self,g): self.generated_H16_chunks=0
    def propose(self,obs):
        self.calls+=1;self.generated_H16_chunks+=1
        return dict(raw_action=np.array([0,0,0,-1.]))
class FakeInputs:
    def load(self,r): return {},[]

class Tests(unittest.TestCase):
    def requests(self,n=114):
        return dict(requests=[dict(sample_id=str(i),sample_sha256=str(i),cohort='base30_fit',known_goal_xy=[0,0]) for i in range(n)])
    def test_exact_finite_calls_and_receipts(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            s=FakeStudent();out=Path(tmp)
            rows=w.execute_requests(self.requests(),s,FakeInputs(),out,lambda:None,lambda:None)
            self.assertEqual(s.calls,len(rows));self.assertEqual(s.calls,114)
            self.assertEqual(len(list(out.glob('*INTENT.json'))),114)
    def test_timeout_after_reservation_is_not_confirmed_or_retried(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            s=FakeStudent();out=Path(tmp)
            def sync(): raise TimeoutError('synthetic')
            with self.assertRaises(TimeoutError):w.execute_requests(self.requests(),s,FakeInputs(),out,lambda:None,sync)
            self.assertEqual(s.calls,1);self.assertEqual(len(list(out.glob('*INTENT.json'))),1)
            self.assertEqual(len(list(out.glob('*RESULT.json'))),0)
            with self.assertRaises(FileExistsError):w.execute_requests(self.requests(),s,FakeInputs(),out,lambda:None,lambda:None)
            self.assertEqual(s.calls,1)
    def test_environment_mismatch_no_fallback(self):
        e=dict(platform='linux',python=[3,13],versions=w.PACKAGES)
        for k,v in [('platform','win32'),('python',[3,12]),('versions',{})]:
            bad=copy.deepcopy(e);bad[k]=v
            with self.assertRaises(ValueError):w.check_environment(bad,e)
    def test_stop_before_any_call(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            s=FakeStudent()
            def stop():raise RuntimeError('STOP')
            with self.assertRaises(RuntimeError):w.execute_requests(self.requests(),s,FakeInputs(),Path(tmp),stop,lambda:None)
            self.assertEqual(s.calls,0)
    def test_actual_owned_subprocess_timeout(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            proc=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(5)'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            result=w.wait_owned(proc,time.monotonic()+.15,Path(tmp)/'STOP')
            self.assertEqual(result,'TIMEOUT');self.assertIsNotNone(proc.poll())

if __name__=='__main__':unittest.main()
