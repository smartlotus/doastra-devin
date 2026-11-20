import json
from pathlib import Path
import shutil
import tempfile
import unittest
from research.pusht_formal_act_20261024.host_exchange import ResumableHostBoundary
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, sha


class ExchangeRecoveryTests(unittest.TestCase):
    def test_confirmed_exchange_restores_without_producer_or_upload(self):
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            base=Path(directory);remote=base/'remote';remote.mkdir();private=base/'private';private.mkdir()
            folder=private/'boundary_1';folder.mkdir();context=dict(task_id='fixture',endpoint='fixture')
            atomic(folder/'REQUEST.json',dict(context,request_id='boundary_1'))
            atomic(folder/'access.json',dict(fixture=True))
            value=dict(context,request_id='boundary_1',sha256=sha(folder/'access.json'),expires_at_epoch=1)
            for name in ('OFFER','CONFIRM','READY'):
                atomic(folder/(name+'.json'),value);atomic(remote/(name+'_boundary_1.json'),value)
            class Client:
                def download(self,source,target): shutil.copyfile(source,target)
                def upload(self,*args): raise AssertionError('Must not upload on restoration')
            def forbidden(*args,**kwargs): raise AssertionError('Must not repeat producer')
            boundary=ResumableHostBoundary(Client(),str(remote),private,base/'active.json',context,forbidden,forbidden)
            self.assertEqual(boundary.restore(),dict(boundary_1='READY'))
            (remote/'CONFIRM_boundary_1.json').unlink()
            with self.assertRaises(FileNotFoundError): boundary.restore()

    def test_unconfirmed_producer_intent_is_not_replayed(self):
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            base=Path(directory);folder=base/'boundary_1';folder.mkdir()
            atomic(folder/'REQUEST.json',dict(task_id='fixture',request_id='boundary_1'))
            boundary=ResumableHostBoundary(None,'unused',base,base/'active',dict(task_id='fixture'),None,None)
            with self.assertRaises(FileNotFoundError): boundary.restore()


if __name__=='__main__': unittest.main()
