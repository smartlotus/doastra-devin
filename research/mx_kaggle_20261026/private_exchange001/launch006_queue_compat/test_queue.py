"""Offline clock and generated-notebook checks; no providers or scientific imports."""
import ast
import hashlib
import unittest
from pathlib import Path
from . import launch

class QueueTests(unittest.TestCase):
    def config(self):
        return dict(total_seconds=4800,frozen_epoch=10000,dispatch_deadline_epoch=10900,
                    not_after_epoch=15700,kernel_ref='lotus30/test',quota_receipt=dict(
                    kernel_ref='lotus30/test',time_quota_verified=True,observed_epoch=10000,
                    available_gpu_seconds=4800))
    def test_six_minute_queue(self):
        cfg=self.config();actual=launch.entry_window(cfg,10360)
        self.assertEqual(actual['not_after_epoch'],15160)
        self.assertEqual(cfg['not_after_epoch'],15700)
    def test_late_queue_rejected(self):
        with self.assertRaises(TimeoutError):launch.entry_window(self.config(),10900.001)
    def test_runtime_and_root_caps(self):
        for now in (10000,10360,10899,10900):
            end=launch.entry_window(self.config(),now)['not_after_epoch']
            self.assertLessEqual(end-now,4800);self.assertLessEqual(end,15700)
        with self.assertRaises(ValueError):launch.entry_window(dict(self.config(),total_seconds=4801),10000)
    def test_submit_age_independent(self):
        launch.submit_window(self.config(),10060)
        with self.assertRaises(TimeoutError):launch.submit_window(self.config(),10060.01)
        with self.assertRaises(ValueError):launch.submit_window(dict(self.config(),quota_receipt=dict(
            self.config()['quota_receipt'],available_gpu_seconds=4799)),10001)
    def test_generated_entry_and_original_source(self):
        cfg=dict(self.config(),job_path='/original/job.py',job_sha256='0'*64)
        body=''.join(launch.notebook(cfg)['cells'][0]['source']);tree=ast.parse(body)
        definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='entry_window')
        ns={};exec(compile(ast.Module(body=[definition],type_ignores=[]),'entry','exec'),ns)
        self.assertEqual(ns['entry_window'](cfg,10360)['not_after_epoch'],15160)
        self.assertLess(body.index('cfg=entry_window'),body.index('signal.setitimer'))
        self.assertLess(body.index('cfg=entry_window'),body.index('p=Path'))
        self.assertEqual(launch.sha(launch.ORIGINAL/'job.py'),'49786d157ae7a2ce949f64824545e6060428a7dda2f6df7c7f025a23cccf1472')
        source=(Path(launch.__file__)).read_text()
        self.assertIn('request.session_timeout_seconds=4800',source)
        self.assertIn("private['expires_at_epoch']<time.time()+2520",source)
        self.assertIn("'3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9'",source)

if __name__=='__main__':unittest.main()
