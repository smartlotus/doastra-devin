"""Real manifest/file checks; no provider, native scene, or model loading."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from .deployment_binding import verify_deployment, sha, digest

ROOT = Path(__file__).resolve().parents[4]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='b1_deployment_test_',dir=ROOT/'.runtime')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = dict(stats={'action':{'mean':[0], 'std':[1]}},data={'fit_ids':['base30']},recipe={'chunk_size':16})
        self.data['contract_id'] = digest(self.data)
        self.write('DATA.json', self.data)
        self.source = self.root/'native_source/lab/env.py'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('ORIGINAL = True\n')
        self.outer = dict(schema='doastra.round2.portable.v1',cubeplace_contract='DATA.json')
        self.model = dict(data_contract_id=self.data['contract_id'],shared_stats_sha256=digest(self.data['stats']),
                          base30_fit_ids=['base30'],recipe=self.data['recipe'],outer_input_contract_id='historical-training')
        self.contract = dict(native_source_files={'lab/env.py':dict(bytes=self.source.stat().st_size,sha256=sha(self.source))})
        self.freeze()

    def write(self, name, value):
        (self.root/name).write_text(json.dumps(value))

    def freeze(self):
        self.outer.pop('contract_id',None)
        self.outer['assets']=[dict(relative_path=p.relative_to(self.root).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
                              for p in sorted(self.root.rglob('*')) if p.is_file() and p.name!='manifest.json']
        self.outer['contract_id']=digest(self.outer)
        self.write('manifest.json',self.outer)
        self.contract['execution_deployment']=dict(contract_id=self.outer['contract_id'],manifest_sha256=sha(self.root/'manifest.json'))

    def test_distinct_training_and_execution_identity_valid(self):
        original=copy.deepcopy(self.model)
        result=verify_deployment(self.root,self.contract,self.model)
        self.assertNotEqual(result['contract_id'],self.model['outer_input_contract_id'])
        self.assertEqual(original,self.model)

    def test_manifest_mutation_after_preparation_rejected(self):
        verify_deployment(self.root,self.contract,self.model)
        self.outer['unexpected']='mutation';self.write('manifest.json',self.outer)
        with self.assertRaisesRegex(ValueError,'manifest bytes'):verify_deployment(self.root,self.contract,self.model)

    def test_source_mutation_after_preparation_rejected(self):
        verify_deployment(self.root,self.contract,self.model)
        self.source.write_text('ORIGINAL = False\n')
        with self.assertRaisesRegex(ValueError,'changed asset'):verify_deployment(self.root,self.contract,self.model)

    def test_valid_new_manifest_cannot_replace_frozen_source(self):
        self.source.write_text('DIFFERENT = True\n');self.freeze()
        with self.assertRaisesRegex(ValueError,'source closure'):verify_deployment(self.root,self.contract,self.model)

    def test_unlisted_source_rejected(self):
        (self.source.parent/'extra.py').write_text('shadow = 1\n')
        with self.assertRaisesRegex(ValueError,'not a manifest asset'):verify_deployment(self.root,self.contract,self.model)

    def test_data_mutation_rejected_even_with_new_outer(self):
        self.data['stats']['action']['mean']=[1]
        self.write('DATA.json',self.data);self.freeze()
        with self.assertRaisesRegex(ValueError,'data identity'):verify_deployment(self.root,self.contract,self.model)

    def test_wrong_data_stats_recipe_fit_or_outer_binding_rejected(self):
        for key,value in [('data_contract_id','other'),('shared_stats_sha256','other'),('recipe',{}),('base30_fit_ids',['other'])]:
            with self.subTest(key=key):
                model=copy.deepcopy(self.model);model[key]=value
                with self.assertRaises(ValueError):verify_deployment(self.root,self.contract,model)
        self.contract['execution_deployment']['contract_id']='other'
        with self.assertRaisesRegex(ValueError,'deployment identity'):verify_deployment(self.root,self.contract,self.model)


if __name__ == '__main__': unittest.main()
