from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch
import time
from .runtime import Boundary, ScopedStop, ExchangeStopped, sha, verify_integration_sources

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'reports/branch1_fresh120_prepare_20261023/candidate_r3'))
from data_lifetime import DataLifetime
import boundary as original_t1


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(temp.cleanup)
        self.base=Path(temp.name);(self.base/'private').mkdir()
        self.raw=Mock();self.raw.expiry.return_value=5000;self.raw.clock.return_value=0
        self.raw.stop=self.base/'STOP'
        self.objects=Mock();self.objects.pending=False
        self.controlled=DataLifetime(self.base,self.raw,self.objects,'test-endpoint')

    def put(self,path,value):
        p=self.base/path;p.write_text(json.dumps(value));return p

    def confirmed(self):
        slot=self.put('private/access.json',{'fixture':True})
        event=dict(request_id='data_renew_001',status='ACTIVE_CONFIRMED',endpoint='test-endpoint',candidate_sha256=sha(slot))
        self.put('private/T1_CLAIM_data_renew_001.json',{})
        self.put('private/T1_TERMINAL_data_renew_001.json',event)
        state=dict(self.controlled.state,credential_renewals=1,credential_events={'data_renew_001':event})
        self.put('QUEUE_STATE.json',state)

    def test_original_lifetime_used_without_inventing_lease(self):
        boundary=Boundary(self.controlled,120);boundary.ensure()
        self.raw.require.assert_called_once_with(120,closeout=False)

    def test_confirmed_sequence_survives_new_child(self):
        self.confirmed();Boundary(self.controlled,120)
        self.assertEqual(self.controlled.state['credential_renewals'],1)

    def test_unclosed_exchange_refused_without_retry(self):
        self.put('private/T1_CLAIM_data_renew_001.json',{})
        with self.assertRaises(ValueError):Boundary(self.controlled,120)

    def test_stop_allows_existing_closeout_but_no_new_update(self):
        boundary=Boundary(self.controlled,120);(self.base/'STOP').touch()
        with self.assertRaises(ScopedStop):boundary.ensure()
        boundary.closeout_only=True;boundary.ensure()
        self.raw.require.assert_called_once_with(120,closeout=True)

    def test_unknown_output_blocks_next_unit(self):
        boundary=Boundary(self.controlled,120);boundary.pending_output=True
        with self.assertRaisesRegex(RuntimeError,'uncertain'):boundary.ensure()
        self.raw.require.assert_not_called()

    def test_rollback_to_older_unconfirmed_slot_refused(self):
        self.confirmed();self.put('private/access.json',{'fixture':'changed'})
        with self.assertRaises(ValueError):Boundary(self.controlled,120)

    def test_missing_integration_sources_refused(self):
        with self.assertRaises(ValueError):
            verify_integration_sources(self.base,{'assets':[],'runtime':{'b1_integration_source_sha256':{}}})

    def test_stop_inside_original_t1_is_not_clean_resume(self):
        self.put('private/access.json',{'expires_at_epoch':time.time()+3600,'fixture':True})
        bound=Boundary(self.controlled,120)
        def interrupted(*args):
            (self.base/'STOP').touch()
            raise original_t1.BoundaryFailure('USER_STOP_AT_CREDENTIAL_BOUNDARY')
        def require(*args,**kwargs):
            original_t1.ensure(self.base,self.controlled.state,self.objects,
                dict(boundary_protocol='doastra.b1.T1.kernel_free.v1',endpoint='test-endpoint',hard_deadline_epoch=time.time()+3600),
                dict(credential_required_validity_seconds=1290,credential_wait_seconds=180),
                force_qualification=True,request_id='data_renew_001')
        self.controlled.require=require
        with patch.object(original_t1,'wait_json',side_effect=interrupted):
            with self.assertRaises(ExchangeStopped):bound.ensure()
        event=json.loads((self.base/'private/T1_TERMINAL_data_renew_001.json').read_text())
        self.assertEqual(event['status'],'REJECTED_NO_NEW_ROOT')
        self.assertEqual(self.controlled.state['credential_request'],'data_renew_001')
