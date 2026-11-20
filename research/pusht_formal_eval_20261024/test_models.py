"""Consumer interoperability with the actual producer; local synthetic bytes only."""
import copy
import unittest
from pathlib import Path
from research.pusht_formal_act_20261024.tests.test_persistence import PersistenceTests
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from research.pusht_formal_act_20261024.portable_unit.formal_identity import model_identity
from research.pusht_formal_act_20261024.portable_unit.export_final import export_final
from research.pusht_formal_eval_20261024.models import validate


class ModelConsumerTests(unittest.TestCase):
    def setUp(self):
        fixture=PersistenceTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.root=fixture.root
        stats={'x':[1,2]}
        for name,value in [('data.json',{'stats':stats}),('config.json',{}),('backbone.json',{})]:
            atomic(self.root/name,value)
        def asset(path):
            p=self.root/path
            return dict(path=str(path),bytes=p.stat().st_size,sha256=sha(p))
        item=dict(id='24_7101',dose=24,seed=7101);out=Path('export')
        self.training=dict(contract_id='LOCAL_FIXTURE',experiment=dict(model_order=[item]),
            model_outputs={item['id']:dict(manifest='export/MODEL_MANIFEST.json')},
            source_sha256={},data_manifest_sha256=sha(self.root/'data.json'),
            config_sha256=sha(self.root/'config.json'),normalization_sha256=digest(stats),
            selection_sha256='0'*64,native_environment_reference={'fixture':True},
            input_assets={'backbone.json':asset('backbone.json')},runtime={'backbone':'backbone.json'})
        identity=model_identity(self.training,item,{'fixture':True})
        _,receipt=fixture.capsule(5000,identity,{'fixture':True})
        atomic(fixture.run/'RUN.json',dict(identity=identity,item=item,mode_family='formal',training_contract_id='LOCAL_FIXTURE'))
        fixture.publisher.checkpoint(receipt,fixture.run/'RUN.json')
        atomic(fixture.run/'TERMINAL.json',dict(status='COMPLETE_FIXED_FINAL',step=5000,
            identity=identity,training_contract_id='LOCAL_FIXTURE',checkpoint=str(receipt)))
        export_final(fixture.run,self.root,self.training,fixture.publisher)
        names=dict(model_manifest=out/'MODEL_MANIFEST.json',model_provider_ref=out/'CHECKPOINT_PROVIDER_REF.json',
            final_archive=out/'final5000.tar',checkpoint=out/read(receipt)['object'],
            final_receipt=out/'FINAL_COMMITTED.json',training_run=out/'RUN.json',
            training_terminal=out/'TERMINAL.json',data_manifest='data.json',config='config.json',backbone='backbone.json')
        self.bindings={key:asset(path) for key,path in names.items()}

    def test_real_producer_export_is_accepted(self):
        _,manifest,stats=validate(self.root,self.bindings,self.training,'24_7101')
        self.assertEqual(manifest['step'],5000)
        self.assertEqual(stats,{'x':[1,2]})

    def test_changed_archive_and_foreign_model_rejected(self):
        with self.assertRaises(ValueError):validate(self.root,self.bindings,self.training,'96_7102')
        p=self.root/self.bindings['final_archive']['path']
        p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Bound model input changed'):
            validate(self.root,self.bindings,self.training,'24_7101')

    def test_rebound_wrong_scientific_input_rejected(self):
        bindings=copy.deepcopy(self.bindings)
        bindings['data_manifest']=bindings['config']
        with self.assertRaisesRegex(ValueError,'Actual scientific input differs'):
            validate(self.root,bindings,self.training,'24_7101')

    def test_verified_alias_cannot_hide_unbound_config(self):
        bindings=copy.deepcopy(self.bindings)
        (self.root/'act_config.json').write_bytes((self.root/'config.json').read_bytes())
        bindings['config']['path']='act_config.json'
        with self.assertRaisesRegex(ValueError,'requires config.json'):
            validate(self.root,bindings,self.training,'24_7101')


if __name__=='__main__':unittest.main()
