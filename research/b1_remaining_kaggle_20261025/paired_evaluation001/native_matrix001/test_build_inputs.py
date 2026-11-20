"""CPU construction tests; miniature data are explicitly test-only evidence."""
from pathlib import Path
import tempfile
import unittest
from .build_inputs import assemble,freeze
from .contract import sha,digest,read
from .execution import immutable


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name)
        self.original=self.base/'original';self.original.mkdir()
        immutable(self.original/'cubeplace_contract.json',dict(contract_id='test-data'))
        (self.original/'array.npy').write_bytes(b'CPU test only')
        m=dict(schema='doastra.round2.portable.v1',fixture_only=False,cubeplace_contract='cubeplace_contract.json',
               runtime={},budget=dict(original_test_bound=1),assets=[dict(relative_path=p.name,size_bytes=p.stat().st_size,sha256=sha(p)) for p in self.original.iterdir()])
        m['contract_id']=digest(m);immutable(self.original/'manifest.json',m)
        self.source=self.base/'source';(self.source/'b1_t1').mkdir(parents=True)
        immutable(self.source/'b1_t1/NAMESPACE.json',dict(line='b1',parent_id='CPU_TEST_ONLY'))
        index=dict(original_outer_contract_id=m['contract_id'],original_data_contract_id='test-data',t1_source_sha256={},sources={
            'b1_t1/NAMESPACE.json':dict(size_bytes=(self.source/'b1_t1/NAMESPACE.json').stat().st_size,sha256=sha(self.source/'b1_t1/NAMESPACE.json'))})
        self.index=self.base/'index.json';immutable(self.index,index)
        self.provider=self.base/'provider.json'
        immutable(self.provider,dict(task_id='CPU_TEST_ONLY',owner_thread='CPU_TEST_ONLY',complete_operation_seconds=10))

    def tearDown(self):self.temp.cleanup()

    def test_prospective_manifest_keeps_original_data_and_does_not_mutate_old(self):
        before=sha(self.original/'manifest.json');dest=self.base/'deployment'
        result=assemble(self.original,self.source,self.index,self.provider,dest)
        self.assertEqual(result['provider_calls'],0)
        self.assertEqual(sha(self.original/'manifest.json'),before)
        self.assertEqual(sha(dest/'array.npy'),sha(self.original/'array.npy'))
        self.assertEqual(read(dest/'manifest.json')['execution_scope']['optimizer_updates'],0)
        self.assertEqual(len(read(dest/'manifest.json')['execution_scope']['allowed_model_ids']),6)
        self.assertTrue((dest/'research/b1_remaining_kaggle_20261025/paired_evaluation001/native_matrix001/production_hooks.py').is_file())

    def test_source_drift_stops_before_destination(self):
        (self.source/'b1_t1/NAMESPACE.json').write_text('{}')
        dest=self.base/'deployment'
        with self.assertRaisesRegex(ValueError,'source packet differs'):
            assemble(self.original,self.source,self.index,self.provider,dest)
        self.assertFalse(dest.exists())

    def test_infinite_operation_bound_rejected_before_materialization(self):
        bad=self.base/'bad.json';bad.write_text('{"task_id":"test","owner_thread":"test","complete_operation_seconds":1e999}')
        with self.assertRaisesRegex(ValueError,'finite'):
            assemble(self.original,self.source,self.index,bad,self.base/'deployment')

    def test_missing_real_exposure_spec_never_writes_job(self):
        spec=self.base/'spec.json';immutable(spec,dict(project_root=str(self.base)))
        with self.assertRaises(KeyError):freeze(spec,self.base/'job')
        self.assertFalse((self.base/'job').exists())


if __name__=='__main__':unittest.main()
