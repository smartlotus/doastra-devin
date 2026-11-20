"""Finite-account, root lookahead and immutable credential selection tests."""
from pathlib import Path
import json
import tempfile
import unittest

from scripts.colab_cli_20261020.m2_common import (
    PRECISION, cost_decision, may_open, message, verify_message, sha, short_credential,quota_admission)


class Tests(unittest.TestCase):
    def test_null_capacity_is_not_guessed_zero_or_infinite(self):
        base={'provider_quota_admitted':True,'provider_quota_evidence_ref':{'path':'fixture-only'},'provider_available_bytes':None}
        with self.assertRaises(ValueError):quota_admission(base,100)
        quota_admission(dict(base,provider_quota_mode='PROVIDER_REPORTED_UNLIMITED'),100)
        with self.assertRaises(ValueError):quota_admission(dict(base,provider_available_bytes=99),100)
        quota_admission(dict(base,provider_available_bytes=100),100)
    def test_raw_precision_does_not_create_display_credit(self):
        sample=dict(precision_source=PRECISION,balance=194.90514979833947,
                    account_total_rate_cu_hour=.16,sample_epoch=1000)
        result=cost_decision(sample,194.90614979833947,1000)
        self.assertTrue(result['allow_root'])
        self.assertEqual(result['peak_drawdown'],'0.00100000000000')
        with self.assertRaises(ValueError):
            cost_decision(dict(sample,precision_source='FORMATTED_TWO_DECIMALS',balance=194.91),
                          194.90614979833947,1000)

    def test_real_credit_cap_stale_and_nonfinite_are_not_admitted(self):
        sample=dict(precision_source=PRECISION,balance=194.91,account_total_rate_cu_hour=.08,sample_epoch=1000)
        self.assertEqual(cost_decision(sample,194.90,1000)['reason'],'REAL_CREDIT_RECONCILIATION_REQUIRED')
        self.assertEqual(cost_decision(dict(sample,balance=193.90),194.90,1000)['reason'],'M2_SHARED_CAP')
        self.assertEqual(cost_decision(dict(sample,balance=175.9),194.90,1000)['reason'],'ROUND_STOP_NEW_CAP')
        for update in ({'sample_epoch':900},{'balance':float('nan')},{'account_total_rate_cu_hour':None}):
            with self.assertRaises((ValueError,TypeError)):
                cost_decision(dict(sample,**update),194.90,1000)

    def test_complete_root_reservation_and_pending_queue_are_required(self):
        args=dict(now=1000,collection_started=1000,lease_deadline=15000,
                  token_expiry=5000,pending=[],cost={'continue_work':True,'allow_root':True,
                                                    'sample_epoch':1000,'precision_source':PRECISION})
        self.assertEqual(may_open(**args),'ADMIT')
        self.assertEqual(may_open(**dict(args,pending=[{'id':'raw'}])),'UNCONFIRMED_RAW_BACKPRESSURE')
        self.assertEqual(may_open(**dict(args,token_expiry=3699)),'ACCESS_CANNOT_COVER_NATIVE_AUDIT_SYNC_PLUS120S')
        self.assertEqual(may_open(**dict(args,lease_deadline=4179)),'LEASE_FULL_UNIT_AND_CLOSEOUT_RESERVATION')
        self.assertEqual(may_open(**dict(args,collection_started=-3621)),'COLLECTION_FULL_UNIT_RESERVATION')

    def test_mailbox_ownership_and_integrity_before_selection(self):
        value=message(dict(contract_id='c',endpoint='own',request_id='root_1'))
        self.assertIs(verify_message(value,'c','own'),value)
        for broken in (dict(value,endpoint='other'),dict(value,request_id='root_2')):
            with self.assertRaises(ValueError):verify_message(broken,'c','own')

    def test_access_file_never_accepts_refresh_secret_or_faked_expiry(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'access.json'
            scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file']
            path.write_text(json.dumps(dict(access_token='SYNTHETIC',scopes=scopes,expires_at_epoch=5000)))
            self.assertEqual(short_credential(path,sha(path),4900)['expires_at_epoch'],5000)
            with self.assertRaises(ValueError):short_credential(path,sha(path),5001)
            path.write_text(json.dumps(dict(access_token='SYNTHETIC',scopes=[],expires_at_epoch=9000,refresh_token='NOT_ALLOWED')))
            with self.assertRaises(ValueError):short_credential(path,sha(path),4900)


if __name__=='__main__':unittest.main()
