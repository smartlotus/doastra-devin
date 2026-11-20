from pathlib import Path
import tempfile
import unittest
from .design import specification
from .evaluate import evaluate
from research.pusht_act_pool_20261021.portable_unit.manifest import digest
from research.pusht_act_pool_20261021.portable_unit.state import fingerprint


class PreNativeGates(unittest.TestCase):
    def setUp(self):
        import torch
        root=Path(__file__).resolve().parents[2]/'.runtime/formal_eval_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name)/'run'
        class FixtureModel:
            training=False
            def state_dict(self):return {'fixture':torch.zeros(1)}
            def parameters(self):return []
        model=FixtureModel();stats={'fixture':'not-scientific-input'}
        self.contract=specification();self.contract.update(status='FROZEN_MODEL_INPUTS_BOUND',model_bindings={})
        self.models={}
        for dose in (24,96):
            for seed in (7101,7102):
                key=f'{dose}_{seed}';identity=dict(model_id=key,dose=dose,seed=seed,step=5000,checkpoint_sha256='a'*64,
                    tensor_fingerprint=fingerprint(model.state_dict()),normalization_sha256=digest(stats))
                self.contract['model_bindings'][key]=identity;self.models[key]=(model,dict(stats),dict(identity))

    def forbidden(self,*args,**kwargs):raise AssertionError('No native/physics/provider-unit execution permitted')

    def test_actual_stats_must_match_before_episode_open(self):
        self.models['24_7101'][1]['fixture']='changed'
        with self.assertRaisesRegex(ValueError,'Actual normalization'):
            evaluate(self.contract,self.folder,self.models,self.forbidden,self.forbidden,self.forbidden,device='cpu')
        self.assertEqual(list(self.folder.rglob('OPEN.json')),[])

    def test_bad_open_receipt_stops_before_native(self):
        with self.assertRaisesRegex(ValueError,'Exact durable provider OPEN'):
            evaluate(self.contract,self.folder,self.models,self.forbidden,self.forbidden,
                     lambda path,unit:{'tier':'UNCONFIRMED'},device='cpu')
        self.assertEqual(len(list(self.folder.rglob('OPEN.json'))),1)
        self.assertEqual(list(self.folder.rglob('OPEN_PROVIDER.json')),[])


if __name__=='__main__':unittest.main()
