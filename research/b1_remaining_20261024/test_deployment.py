from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import deployment as d

ROOT=Path(__file__).resolve().parents[2]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        check=patch.object(d,"scoped_order",return_value=[dict(id=d.MODEL,dose=120,seed=886101)])
        check.start();self.addCleanup(check.stop)
        temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(temp.cleanup)
        self.base=Path(temp.name);self.old=self.base/'old';self.old.mkdir();self.source=self.base/'source';self.source.mkdir()
        d.atomic(self.old/'cubeplace_contract.json',{'contract_id':'fixture-data'})
        d.atomic(self.old/'features.json',{'fixture':True})
        self.outer=dict(schema='doastra.round2.portable.v1',fixture_only=False,cubeplace_contract='cubeplace_contract.json',
            runtime={'versions':{'fixture':'1'},'lerobot_source_hashes':{'fixture.py':'fixture'}},
            budget={'max_interval_seconds':300,'max_cloud_lag_seconds':180},
            assets=[dict(relative_path=p.name,size_bytes=p.stat().st_size,sha256=d.sha(p)) for p in self.old.iterdir()])
        self.outer['contract_id']=d.digest(self.outer);d.atomic(self.old/'manifest.json',self.outer)
        self.oldbytes=(self.old/'manifest.json').read_bytes()
        self.a=patch.object(d,'ORIGINAL_OUTER',self.outer['contract_id']);self.a.start();self.addCleanup(self.a.stop)
        self.b=patch.object(d,'ORIGINAL_DATA','fixture-data');self.b.start();self.addCleanup(self.b.stop)
        for name in ['cubeplace_unit/worker.py','b1_t1/NAMESPACE.json']:
            p=self.source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
        self.index=self.base/'index.json'
        d.atomic(self.index,dict(original_outer_contract_id=d.ORIGINAL_OUTER,original_data_contract_id=d.ORIGINAL_DATA,
            sources={p.relative_to(self.source).as_posix():dict(size_bytes=p.stat().st_size,sha256=d.sha(p)) for p in self.source.rglob('*') if p.is_file()},
            b1_integration_source_sha256={},t1_source_sha256={}))
        self.env=self.base/'env.json';d.atomic(self.env,dict(self.outer['runtime'],provider_ref={
            'sha256':'2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f'}))
        self.spec=dict(allowed_model_ids=[d.MODEL],formal_updates=10000,qualification_optimizer_calls=3,
            max_allocations=1,replacement_allocations=0,development_roots=[],offline_root=None,offline_frames=[],external_completed_prefix={"fixture":"tested separately"},
            resource_evidence='LOCAL_FIXTURE_ONLY',resource_observations=dict(cu_available_observed=1,cu_per_hour_observed=1,
            seconds_per_update_observed=1,prep_io_qualification_hours=1))

        index=d.read(self.index);refs={}
        for key in ('acceptance','archive','registration'):
            p=self.source/(key+'.fixture');p.write_text('evidence-copy-fixture')
            refs[key]=dict(path=p.name,bytes=p.stat().st_size,sha256=d.sha(p))
            index['sources'][p.name]=dict(size_bytes=p.stat().st_size,sha256=d.sha(p))
        d.atomic(self.index,index,replace=True);self.spec['external_completed_prefix']=refs

    def run_assembly(self):return d.assemble(self.old,self.source,self.index,self.env,self.spec,self.base/'new')

    def test_new_identity_preserves_original_data_and_manifest(self):
        current=self.run_assembly()
        self.assertNotEqual(current['contract_id'],d.ORIGINAL_OUTER)
        self.assertEqual((self.old/'manifest.json').read_bytes(),self.oldbytes)
        self.assertEqual(d.sha(self.old/'features.json'),d.sha(self.base/'new/features.json'))
        self.assertEqual(current['execution_scope']['allowed_model_ids'],[d.MODEL])
        self.assertTrue(current['deployment_provenance']['actual_GPU_qualification_required'])
        with self.assertRaises(FileExistsError):self.run_assembly()

    def test_historical941000_replay_refused_before_destination(self):
        self.spec['development_roots']=[941000]
        with self.assertRaises(ValueError):self.run_assembly()
        self.assertFalse((self.base/'new').exists())

    def test_changed_source_refused_before_destination(self):
        (self.source/'cubeplace_unit/worker.py').write_text('changed')
        with self.assertRaises(ValueError):self.run_assembly()
        self.assertFalse((self.base/'new').exists())

    def test_predecessor_omitted_from_source_index_refused(self):
        index=d.read(self.index);del index['sources']['archive.fixture'];d.atomic(self.index,index,replace=True)
        with self.assertRaisesRegex(ValueError,'source index'):self.run_assembly()
        self.assertFalse((self.base/'new').exists())
