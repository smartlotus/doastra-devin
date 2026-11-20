"""No-network regression tests for the SDK subprocess boundary."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read
from . import segment_dispatch as module
from .test_reference_dispatch import Client


class SegmentDispatchTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        source='{"cells": [], "nbformat": 4}'
        notebook=self.root/'notebook.ipynb';notebook.write_text(source)
        self.output=self.root/'SAVE_RESPONSE_RAW.json'
        self.config=dict(slug='lotus30/test-unit',title='B1 test unit',notebook=str(notebook),
                         datasets=['lotus30/test-data/1'],session_timeout_seconds=2400)
        intent=dict(schema='b1.provider-lifecycle.v1',automatic_replay=False,
            status='INTENT_CREATED',provider_calls=0,kernel_ref=self.config['slug'],
            notebook_sha256=hashlib.sha256(source.encode()).hexdigest(),budget_seconds=2400)
        atomic(self.root/'INTENT.json',intent);atomic(self.root/'STATE.json',intent)
        atomic(self.root/'SAVE_ATTEMPT.json',dict(kernel_ref=self.config['slug'],automatic_replay=False))
        self.raw=dict(kernelId=123,versionNumber=1,ref='/code/'+self.config['slug'])
        mocked=patch.object(module,'request',return_value=object());mocked.start();self.addCleanup(mocked.stop)
    def send(self,client):
        return module.dispatch(self.config,self.output,N(build_kaggle_client=lambda:client))

    def test_success_once_and_repeat_before_send(self):
        client=Client(self.raw)
        self.assertEqual(self.send(client),self.raw)
        self.assertEqual(read(self.output),self.raw)
        with self.assertRaises(FileExistsError):self.send(client)
        self.assertEqual(len(client.calls),1)
        self.assertEqual(client.calls[0],dict(allow_redirects=False,timeout=(15,90)))

    def test_timeout_retains_unknown_without_resend(self):
        client=Client(self.raw,error=TimeoutError())
        with self.assertRaises(TimeoutError):self.send(client)
        with self.assertRaises(FileExistsError):self.send(client)
        self.assertEqual(len(client.calls),1)
        self.assertEqual(read(self.root/'SDK_SEND_ERROR.json')['status'],'UNKNOWN_RECONCILE_NO_RETRY')
        self.assertFalse(self.output.exists())

    def test_receipt_disk_failure_retains_attempt(self):
        client=Client(self.raw);real=module.atomic
        def fail(path,value):
            if Path(path)==self.output:raise OSError('fixture')
            return real(path,value)
        with patch.object(module,'atomic',side_effect=fail):
            with self.assertRaises(OSError):self.send(client)
        with self.assertRaises(FileExistsError):self.send(client)
        self.assertEqual(len(client.calls),1)

    def test_changed_source_does_not_send(self):
        client=Client(self.raw)
        Path(self.config['notebook']).write_text('changed')
        with self.assertRaises(ValueError):self.send(client)
        self.assertEqual(client.calls,[])
        self.assertFalse((self.root/'SDK_SEND_ATTEMPT.json').exists())

    def test_concurrent_subprocess_attempts_have_one_winner(self):
        barrier=threading.Barrier(2);clients=[Client(self.raw),Client(self.raw)]
        def make_request(*args):barrier.wait(timeout=5);return object()
        def send(client):
            try:self.send(client);return 'sent'
            except FileExistsError:return 'refused'
        with patch.object(module,'request',side_effect=make_request),ThreadPoolExecutor(2) as pool:
            result=list(pool.map(send,clients))
        self.assertCountEqual(result,['sent','refused'])
        self.assertEqual(sum(len(c.calls) for c in clients),1)

    def test_cli_success_does_not_call_main_twice(self):
        tree=ast.parse(Path(module.__file__).read_text())
        entries=[n for n in tree.body if isinstance(n,ast.If) and
                 isinstance(n.test,ast.Compare) and ast.unparse(n.test)=="__name__ == '__main__'"]
        calls=[]
        exec(compile(ast.Module(body=entries,type_ignores=[]),'entry-fixture','exec'),
             {'__name__':'__main__','main':lambda:calls.append('send')})
        self.assertEqual(calls,['send'])


if __name__=='__main__':unittest.main()
