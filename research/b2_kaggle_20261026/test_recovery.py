import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import recovery as r
from .intake import receive_registered, sha


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.d=Path(tempfile.mkdtemp(prefix='fixture_',dir=r.OUTPUT))

    def fake_plan(self, data=b'original-bytes'):
        ref=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),file_id='exact-original-id')
        return dict(objects=[dict(name='one.tar',ref=ref,original_path=str(self.d/'original.tar'))],
                    disk_admission=dict(unpack_upper_bound_bytes=0,small_metadata_reserve_bytes=0))

    def test_full_actual_plan_has_exact_missing22(self):
        p=r.plan()
        self.assertEqual(len(p['objects']),41)
        self.assertEqual(p['restore_count'],22)
        self.assertEqual(p['pending_roots'],list(range(944095,944115)))
        self.assertEqual(sum(x['status']=='PRESERVE_CORRUPT_RESTORE_SEPARATELY' for x in p['objects']),1)

    def test_fake_transport_preserves_original_partial_and_reuses_restored(self):
        p=self.fake_plan(); original=Path(p['objects'][0]['original_path']);original.write_bytes(b'partial')
        calls=[]
        class API:
            def verify_bytes(self, file_id,digest,size,output):
                calls.append((file_id,digest,size));output.write(b'original-bytes')
        with patch.object(r,'bind'),patch.object(r,'pending_batch',return_value=[1]):
            self.assertEqual(r.restore_missing(p,self.d/'restored',API())['downloaded'],1)
            self.assertEqual(r.restore_missing(p,self.d/'restored',API())['downloaded'],0)
        self.assertEqual(len(calls),1);self.assertEqual(original.read_bytes(),b'partial')

    def test_transport_failure_keeps_pending_and_does_not_retry(self):
        p=self.fake_plan()
        class API:
            def verify_bytes(self,*args,output):
                output.write(b'partial');raise TimeoutError('fixture')
        with patch.object(r,'bind'),patch.object(r,'pending_batch',return_value=[1]):
            with self.assertRaises(TimeoutError):r.restore_missing(p,self.d/'restored',API())
            with self.assertRaisesRegex(ValueError,'RECONCILIATION'):r.restore_missing(p,self.d/'restored',API())
        self.assertTrue((self.d/'restored/one.tar.pending').exists())

    def test_wrong_restored_hash_refused(self):
        p=self.fake_plan();(self.d/'one.tar').write_bytes(b'bad')
        with patch.object(r,'bind'),self.assertRaisesRegex(ValueError,'NOT_RESTORED'):
            r.restored_paths(p,self.d)

    def test_completed_batch_skips_without_transport(self):
        with patch.object(r,'bind'),patch.object(r,'pending_batch',return_value=[]):
            self.assertEqual(r.restore_missing(self.fake_plan(),self.d/'none',None)['downloaded'],0)
            self.assertFalse((self.d/'none').exists())

    def test_original_pending_refuses_replay(self):
        (self.d/'SCOPE.json').write_text(json.dumps(dict(allowed_roots=[1])))
        (self.d/'ATTEMPT.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'PARTIAL_ATTEMPT'):r.pending_batch(self.d)

    def test_unchanged_committed_batch_is_no_work(self):
        (self.d/'SCOPE.json').write_text(json.dumps(dict(source_handoff_sha256='h')))
        (self.d/'processed').mkdir();(self.d/'processed/result.json').write_text('{}')
        (self.d/'processed/COMMITTED.json').write_text(json.dumps(dict(handoff_sha256='h',files={'result.json':sha(self.d/'processed/result.json')})))
        self.assertEqual(r.pending_batch(self.d),[])

    def test_outside_output_rejected(self):
        with self.assertRaises(ValueError):r.confined(r.ROOT/'reports/branch2_expert_batch04_20261023')

    def test_prepare_refuses_incomplete_before_creating_output(self):
        with patch.object(r,'bind',return_value=r.OLD),patch.object(r,'pending_batch',return_value=[1]), \
                patch.object(r,'restored_paths',side_effect=ValueError('SOURCE_NOT_RESTORED')),patch.object(r,'EXECUTION',self.d/'execution'):
            with self.assertRaisesRegex(ValueError,'NOT_RESTORED'):
                r.prepare_execution({},self.d/'restore',self.d/'execution')
        self.assertFalse((self.d/'execution').exists())

    def test_prepare_maps_original_sources_without_analysis(self):
        old=self.d/'old';old.mkdir();(old/'analyze.py').write_text('# fixture; no execution')
        source=self.d/'verified';source.write_bytes(b'original-bytes')
        p=self.fake_plan();p['source_files']={'analyze.py':sha(old/'analyze.py')}
        with patch.object(r,'bind',return_value=old),patch.object(r,'pending_batch',return_value=[1]), \
                patch.object(r,'restored_paths',return_value={'one.tar':source}),patch.object(r,'EXECUTION',self.d/'execution'):
            result=r.prepare_execution(p,self.d/'restore',self.d/'execution')
        self.assertEqual(result['status'],'ORIGINAL_ANALYZER_STAGED_NOT_EXECUTED')
        self.assertEqual((self.d/'execution/inputs/one.tar').read_bytes(),source.read_bytes())
        self.assertFalse((self.d/'execution/processed').exists())

    def test_registered_actual_abi_and_changed_root(self):
        source=json.loads((r.OUTPUT/'SOURCE_RECEIPT_001.json').read_bytes())
        registration=dict(producer_abi='B1_FORMAL_STUDENT_RESULT_ARCHIVE_V1',root=941001,split='development',
            model=dict(id='dose30_seed886101',dose=30,seed=886101),formal_updates=10000,
            native_contract_sha256=source['members']['NATIVE_CONTRACT.json']['sha256'],
            acceptance_sha256=source['acceptance_sha256'],archive_sha256=source['archive_sha256'])
        p=self.d/'registration.json';p.write_text(json.dumps(registration))
        result=receive_registered(source['archive'],source['acceptance'],source['acceptance_sha256'],p,sha(p))
        self.assertEqual(result['new_diagnostic_units'],0)
        registration['root']=941002;p.write_text(json.dumps(registration))
        with self.assertRaisesRegex(ValueError,'STUDENT_SCOPE'):
            receive_registered(source['archive'],source['acceptance'],source['acceptance_sha256'],p,sha(p))


if __name__=='__main__':unittest.main()
