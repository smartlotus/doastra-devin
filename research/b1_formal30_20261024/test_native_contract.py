"""Exercise prospective binding with real scopes; no model or native execution."""
from pathlib import Path
import unittest
import numpy as np
from .native_contract import make_scope,read

ROOT=Path(__file__).resolve().parents[2]


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.science=read(ROOT/'reports/project_review_merged_20261021/B1_FIRST_FORMAL30_STUDENT_SCOPE_20261023.json')
        self.template=read(ROOT/'reports/branch1_student_one_20261022/CONTRACT.json')
        self.expected=dict(item={'id':'dose30_seed886101','dose':30,'seed':886101},recipe=self.science['model']['architecture_reference'],
                           model_sha256='fixture_weights',shared_stats_sha256='fixture_stats',
                           data_contract_id='fixture_data',inference_contract_id='fixture_inference')

    def build(self):return make_scope(self.science,self.template,self.expected,'fixture_capsule',{},'worker','audit')

    def test_new_root_and_original_native_caps(self):
        scope=self.build()
        self.assertEqual(scope['caps'],self.science['student_delivery']['caps'])
        self.assertEqual(scope['root'],941001)
        self.assertEqual(scope['inference_seed'],1941001)
        self.assertNotEqual(scope['initial_goal_xy'],self.template['initial_goal_xy'])
        rng=np.random.default_rng(941001)
        np.testing.assert_array_equal(scope['initial_object_xy'],[.24,0.]+rng.uniform(-.008,.008,2))
        np.testing.assert_array_equal(scope['initial_goal_xy'],[.24,.065]+rng.uniform(-.008,.008,2))
        self.assertFalse(scope['release_eligible'])
        self.assertNotIn('effective_training_updates',scope)

    def test_old_root_and_wrong_model_rejected(self):
        self.science['student_delivery']['root']=941000
        with self.assertRaises(ValueError):self.build()
        self.science['student_delivery']['root']=941001
        self.expected['item']['id']='dose120_seed886101'
        with self.assertRaises(ValueError):self.build()


if __name__=='__main__':unittest.main()
