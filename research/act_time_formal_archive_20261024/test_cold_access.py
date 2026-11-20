import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from research.act_time_20261021.formal_access import SCOPES,PROTOCOL,BoundaryPause
from research.act_time_20261021.formal_contract import file_sha,read,digest
from research.act_time_20261021.formal_ledger import durable_new
from .cold_access import Boundary,active_slot


class ColdAccessTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.slot=self.root/'private/access.json'
        self.value=dict(access_token='fixture-only',expires_at_epoch=2000,scopes=sorted(SCOPES))
        durable_new(self.slot,self.value);self.sha=file_sha(self.slot)
        self.identity=dict(protocol=PROTOCOL,scope_id='ACT-TIME-FORMAL36-001',
            owner_thread='01a15f00-677a-7382-b9ae-2cfbdee04592',contract_sha256='a'*64,
            data_manifest_sha256='b'*64,model_manifest_sha256='c'*64,
            endpoint='fixture',notebook_uuid='fixture',namespace_parent_id='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO')
        self.auth=SimpleNamespace(path=self.slot)
        self.boundary=Boundary(self.root,self.identity,self.auth,
            lambda rid:dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=self.identity['namespace_parent_id']),
            required_seconds=1200,initial_sha256=self.sha,clock=lambda:100)

    def test_valid_initial_slot_handoff_no_exchange(self):
        with patch.object(self.boundary.worker,'boundary') as renewal:
            receipt=self.boundary.handoff();renewal.assert_not_called()
        self.assertEqual(active_slot(self.root,receipt,self.identity,self.sha,1300),self.slot)
        with self.assertRaises(FileExistsError):self.boundary.handoff()

    def test_real_worker_exchange_hands_off_new_confirmed_slot(self):
        self.boundary.clock=lambda:1000
        def host_wait(path,rid):
            if path.name.startswith('OFFER_'):
                temp=self.root/'private/new.json'
                durable_new(temp,dict(self.value,expires_at_epoch=10000))
                sha=file_sha(temp);slot=temp.with_name('access-'+rid+'-'+sha+'.json');temp.rename(slot)
                result=dict(self.identity,request_id=rid,path=str(slot),sha256=sha,expires_at_epoch=10000)
            else:
                active=read(self.root/('ACTIVE_'+rid+'.json'))
                result=dict(self.identity,request_id=rid,sha256=active['sha256'])
            durable_new(path,result);return result
        with patch.object(self.boundary.worker,'wait',side_effect=host_wait),patch('research.act_time_20261021.formal_access.time.time',return_value=1000):
            receipt=self.boundary.handoff()
        self.assertNotEqual(self.auth.path,self.slot)
        self.assertEqual(receipt['request_id'],'001-'+digest('cold-credential-1')[:16])
        self.assertNotEqual(receipt['request_id'],'001-'+digest('qualification')[:16])
        self.assertEqual(active_slot(self.root,receipt,self.identity,self.sha,2200),self.auth.path)
        (self.root/('CONFIRM_'+receipt['request_id']+'.json')).unlink()
        with self.assertRaises(FileNotFoundError):active_slot(self.root,receipt,self.identity,self.sha,2200)

    def test_stop_inflight_and_changed_initial_refuse_before_exchange(self):
        self.boundary.inflight=True
        with self.assertRaises(RuntimeError):self.boundary.ensure()
        self.boundary.inflight=False;(self.root/'STOP').touch()
        with self.assertRaises(BoundaryPause):self.boundary.ensure()
        (self.root/'STOP').unlink();self.slot.write_text('{}')
        with self.assertRaises(ValueError):self.boundary.ensure()

    def test_handoff_rejects_foreign_identity_expired_or_traversal(self):
        receipt=self.boundary.handoff()
        for altered in (dict(receipt,initial_sha256='f'*64),dict(receipt,path='../access.json'),
                        dict(receipt,identity=dict(self.identity,endpoint='other'))):
            with self.assertRaises(ValueError):active_slot(self.root,altered,self.identity,self.sha,1300)
        with self.assertRaises(ValueError):active_slot(self.root,receipt,self.identity,self.sha,3000)
