from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import tempfile
import unittest

import controller_access as access
import drive_transport as transport


class Tests(unittest.TestCase):
    def arguments(self,directory,**changes):
        args=dict(auth=SimpleNamespace(bearer=lambda force=False:('ACCESS_ONLY',datetime.fromtimestamp(5000,timezone.utc))),
            private=directory,line='b1',endpoint='owned-exact-endpoint',lease_deadline=4000,
            unit_seconds=180,closeout_seconds=600,sync_seconds=60,pending=[],max_unconfirmed=1,
            max_lag_seconds=120,publish=lambda p,**kw:dict(endpoint=kw['endpoint'],remote_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),verified_readback=True),
            clock=lambda:1000)
        args.update(changes);return args

    def test_renew_publish_readback_then_reuse_without_second_call(self):
        with tempfile.TemporaryDirectory() as temp:
            calls=[]
            def publisher(path,**kwargs):
                value=transport.read(path);self.assertEqual(set(value),{'access_token','expires_at_epoch','scopes'})
                calls.append(1);return dict(endpoint=kwargs['endpoint'],remote_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),verified_readback=True)
            args=self.arguments(Path(temp),publish=publisher)
            self.assertTrue(access.tick(**args)['start_new_work'])
            reused=access.tick(**args)
            self.assertTrue(reused['sync_allowed']);self.assertFalse(reused['credential_renewed']);self.assertEqual(len(calls),1)

    def test_failed_publish_blocks_new_work_preserves_old_slot_and_redacts(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);slot=directory/'short/access-b1.json';transport.save(slot,dict(access_token='old',expires_at_epoch=1100,scopes=transport.SCOPES));old=slot.read_bytes()
            def fail(*args,**kwargs):raise OSError('SECRET_TOKEN_PRIVATE_URL')
            result=access.tick(**self.arguments(directory,publish=fail))
            self.assertFalse(result['start_new_work']);self.assertFalse(result['sync_allowed'])
            self.assertEqual(slot.read_bytes(),old);self.assertNotIn('SECRET',str(result))

    def test_pending_checkpoint_blocks_new_work_but_can_drain(self):
        with tempfile.TemporaryDirectory() as temp:
            pending=[dict(id='g001',created_epoch=900)];before=copy.deepcopy(pending)
            result=access.tick(**self.arguments(Path(temp),pending=pending))
            self.assertFalse(result['start_new_work']);self.assertTrue(result['sync_allowed'])
            self.assertEqual(result['reason'],'UNCONFIRMED_GENERATION_CAP');self.assertEqual(pending,before)
            pending[0]['created_epoch']=800
            self.assertEqual(access.tick(**self.arguments(Path(temp),pending=pending))['reason'],'CLOUD_CONFIRMATION_LAG')

    def test_refresh_before_unit_and_stop_when_actual_expiry_insufficient(self):
        with tempfile.TemporaryDirectory() as temp:
            calls=[]
            def bearer(force=False):
                calls.append(force);return 'token',datetime.fromtimestamp(5000 if force else 1100,timezone.utc)
            result=access.tick(**self.arguments(Path(temp),auth=SimpleNamespace(bearer=bearer)))
            self.assertTrue(result['start_new_work']);self.assertEqual(calls,[False,True])
            self.assertEqual(result['credential_expires_at_epoch'],4600)
        with tempfile.TemporaryDirectory() as temp:
            auth=SimpleNamespace(bearer=lambda force=False:('token',datetime.fromtimestamp(1100,timezone.utc)))
            self.assertFalse(access.tick(**self.arguments(Path(temp),auth=auth))['start_new_work'])

    def test_wrong_endpoint_receipt_cannot_admit_and_closeout_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            publisher=lambda p,**kw:dict(endpoint='another-owner',remote_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),verified_readback=True)
            self.assertFalse(access.tick(**self.arguments(Path(temp),publish=publisher))['start_new_work'])
        with tempfile.TemporaryDirectory() as temp:
            result=access.tick(**self.arguments(Path(temp),lease_deadline=1500))
            self.assertFalse(result['start_new_work']);self.assertTrue(result['sync_allowed']);self.assertEqual(result['reason'],'LEASE_CLOSEOUT_RESERVE')

    def test_malformed_cache_is_not_admission_and_requires_verified_republication(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);slot=directory/'short/access-b1.json';slot.parent.mkdir(parents=True);slot.write_text('broken')
            transport.save(directory/'controller_receipts/b1.json',{})
            result=access.tick(**self.arguments(directory))
            self.assertTrue(result['credential_renewed']);self.assertTrue(result['published_readback'])


if __name__=='__main__':unittest.main()
