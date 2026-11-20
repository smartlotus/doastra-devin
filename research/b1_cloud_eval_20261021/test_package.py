"""Real small metadata/asset fixtures; no ACT load, native calls or trained-model claims."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import adapter

ROOT=Path(__file__).resolve().parents[2]


class PackageCases(unittest.TestCase):
    def packet(self,base,dose,seed):
        environment=base/'fixture_env.py';environment.write_text('# fixture environment only\n')
        package=base/'model';package.mkdir()
        recipe=dict(chunk_size=16,action_steps=4,control_memory='executed_target_v1',
                    task_reference='goal_position_v1',image_size=128,max_delta=.008)
        stats={'action':{'mean':[0]*4,'std':[1]*4}}
        item=dict(id=f'dose{dose}_seed{seed}',dose=dose,seed=seed)
        checkpoint_sha='fixture_recovery_sha_not_real_checkpoint'
        training=dict(schema='doastra.b1.r2.fixed_final_training.v1',dose=dose,seed=seed,updates=10000,
            data_contract='fixture_FRESH120',outer_contract='fixture_outer',normalization_fit_ids=list(range(30)),
            stats_sha256=adapter.digest(stats),recipe=recipe,identity='fixture_identity',checkpoint_sha256=checkpoint_sha)
        training['contract_id']=adapter.digest(training)
        values={'TRAINING_CONTRACT.json':training,'RECIPE.json':recipe,'STATS.json':stats,
            'TASK_CONTRACT.json':{'environment':adapter.sha(environment)},
            'TRAINING_RESULT.json':dict(status='COMPLETE_FIXED_FINAL',step=10000,identity=training['identity']),
            'SOURCE_CHECKPOINT.json':dict(sha256=checkpoint_sha)}
        for name,value in values.items():(package/name).write_text(json.dumps(value),encoding='utf8')
        for name in ('frozen_model/__init__.py','frozen_model/vendor_model.py','frozen_model/vendor_data.py',
            'frozen_model/control_memory.py','portable_unit/__init__.py','portable_unit/manifest.py'):
            p=package/name;p.parent.mkdir(exist_ok=True);p.write_text('# fixture; never imported\n')
        (package/'model.safetensors').write_bytes(b'NOT A MODEL; METADATA FIXTURE ONLY')
        expected=dict(source_profile='FRESH_SAME_CLOUD120_MAX133',item=item,data_contract_id='fixture_FRESH120',
            outer_input_contract_id='fixture_outer',base30_fit_ids=list(range(30)),
            shared_stats_sha256=adapter.digest(stats),recipe=recipe,model_sha256=adapter.sha(package/'model.safetensors'))
        self.reseal(package,expected,training['contract_id'],item,checkpoint_sha)
        return package,expected,environment

    def reseal(self,package,expected,training_id=None,item=None,checkpoint_sha=None):
        path=package/'manifest.json'
        if path.exists():m=adapter.read(path)
        else:m=dict(schema='doastra.round2.portable.v1',bundle_kind='cubeplace_inference',line_id='branch1_cubeplace',
            status='TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE',step=10000,
            training_contract=training_id,registered_model=item,source_checkpoint_sha256=checkpoint_sha)
        m.pop('contract_id',None)
        m['assets']=[dict(relative_path=p.relative_to(package).as_posix(),size_bytes=p.stat().st_size,sha256=adapter.sha(p))
            for p in sorted(package.rglob('*')) if p.is_file() and p!=path]
        m['contract_id']=adapter.digest(m);path.write_text(json.dumps(m),encoding='utf8')
        expected.update(manifest_sha256=adapter.sha(path),inference_contract_id=m['contract_id'])

    def test_six_parameterized_fixed_endpoints_metadata(self):
        for seed in (886101,886102,886103):
            for dose in (30,120):
                with self.subTest(seed=seed,dose=dose),tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                    p,e,env=self.packet(Path(tmp),dose,seed)
                    self.assertEqual(adapter.verify_package(p,e,env)['model_id'],e['item']['id'])

    def test_old_model_or_wrong_source_stats_endpoint_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            p,e,env=self.packet(Path(tmp),30,886101)
            for key,value in [('source_profile','OLD_WINDOWS101'),('data_contract_id','old_base30'),
                              ('outer_input_contract_id','old_outer'),('base30_fit_ids',list(range(1,31)))]:
                wrong=deepcopy(e);wrong[key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):adapter.verify_package(p,wrong,env)
            for key,value in [('dose',120),('seed',886102)]:
                wrong=deepcopy(e);wrong['item'][key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):adapter.verify_package(p,wrong,env)
            (p/'model.safetensors').write_bytes(b'CORRUPTED')
            with self.assertRaises(ValueError):adapter.verify_package(p,e,env)

    def test_self_consistent_manifest_cannot_hide_wrong_recovery_provenance(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            p,e,env=self.packet(Path(tmp),120,886103)
            (p/'SOURCE_CHECKPOINT.json').write_text(json.dumps(dict(sha256='different_checkpoint')))
            self.reseal(p,e)
            with self.assertRaisesRegex(ValueError,'checkpoint provenance'):adapter.verify_package(p,e,env)


if __name__=='__main__':unittest.main()
