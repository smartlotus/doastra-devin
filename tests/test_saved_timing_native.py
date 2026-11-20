"""Pure CPU fake-boundary checks; no real MuJoCo/renderer/cloud calls."""
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.colab_cli_20261020.saved_timing_native import (
    EXPECTED, API_LIMITS, Ledger, PublicCalls, verify_authorization, digest,
    load_fixture, contrast_verdict,
)


class TimingTests(unittest.TestCase):
    def contract(self):
        c={'version':'fixture'};c['contract_id']=digest(c);return c

    def authorization(self,c):
        return dict(status='USER_AUTHORIZED',contract_id=c['contract_id'],
            direct_human_authorization_reference='synthetic_fixture_only',maximum_cpu_assignments=1,
            maximum_gpu_assignments=0,hard_deadline=1000.,native_seconds=180,
            maximum_lease_seconds=900,maximum_shared_account_decrease_cu=.5)

    def test_authorization_missing_changed_or_expired_rejected(self):
        c=self.contract();a=self.authorization(c)
        verify_authorization(c,a,10)
        for key,value in [('status','PROPOSAL_ONLY'),('contract_id','old'),
                          ('maximum_cpu_assignments',2),('maximum_gpu_assignments',1),
                          ('hard_deadline',float('nan')),('hard_deadline',200.),
                          ('maximum_lease_seconds',1000)]:
            b=dict(a);b[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):verify_authorization(c,b,10)
        c['version']='drift'
        with self.assertRaises(ValueError):verify_authorization(c,a,10)

    def test_complete_single_control_and_excess_confirmation(self):
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=1):
            l=Ledger(d,10);l.reserve(live_controls=1,live_physics=50)
            for _ in range(50):l.confirm_call('live_physics')
            with self.assertRaises(ValueError):l.confirm_call('live_physics')
            with self.assertRaises(ValueError):l.commit()
            l.confirm_call('live_controls');l.commit()
            self.assertEqual(l.confirmed,dict(live_controls=1,live_physics=50))
            self.assertIsNone(l.pending)
            with self.assertRaises(ValueError):l.reserve(trial_controls=1,trial_physics=50)

    def test_forbidden_api_never_reaches_fake_native_and_bindings_restore(self):
        called=[]
        fake=types.SimpleNamespace(**{k:(lambda *a,_k=k,**kw:called.append(_k)) for k in API_LIMITS})
        before=fake.mj_step
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=1):
            l=Ledger(d,10)
            with PublicCalls(fake,l):
                fake.mj_step()
                with self.assertRaises(ValueError):fake.mj_resetData()
                for _ in range(4):fake.mj_forward()
                with self.assertRaises(ValueError):fake.mj_forward()
            self.assertIs(fake.mj_step,before)
        self.assertEqual(called,['mj_step']+['mj_forward']*4)

    def test_cap_deadline_and_incomplete_transaction_preserved(self):
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=1):
            l=Ledger(d,10);l.charge('model_constructors')
            with self.assertRaises(ValueError):l.charge('model_constructors')
            l.reserve(live_controls=1,live_physics=50)
            with self.assertRaises(ValueError):l.reserve(live_controls=1,live_physics=50)
            self.assertIsNotNone(l.pending)
            with patch('time.time',return_value=11),self.assertRaises(ValueError):l.confirm_call('live_physics')

    def test_contrast_requires_full_frames_and_matches_failed_reference(self):
        old=dict(comparisons=[dict(frame=0,numeric={'q':dict(max_error=0,passed=True)},
            cameras={'cam_top':dict(equal=True,differing_values=0,actual_sha256='old')})])
        current=[dict(frame=i,postforward_numeric=copy.deepcopy(old['comparisons'][0]['numeric']),
            postforward_rgb=copy.deepcopy(old['comparisons'][0]['cameras'])) for i in (0,1,49)]
        self.assertEqual(contrast_verdict(current,old),'PRIOR_FRAME0_AND_FRAME1_POSTFORWARD_CONTRAST_REPRODUCED')
        current[0]['postforward_rgb']['cam_top']['actual_sha256']='changed'
        self.assertEqual(contrast_verdict(current,old),'POSTFORWARD_CONTRAST_DIFFERS_FROM_PRIOR_FAILURE')
        self.assertEqual(contrast_verdict(current[:1],old),'INCOMPLETE_CONTRAST')


if __name__=='__main__':unittest.main()
