from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
import torch
from research.pusht_formal_act_20261024.portable_unit import state as capsule
from .backend import restore_pair_state, Backend
from .staging import training_files


class BackendTests(unittest.TestCase):
    def test_optimizer_restore_does_not_mutate_original(self):
        policy=torch.nn.Linear(2,1);opt=torch.optim.AdamW(policy.parameters(),lr=1e-4)
        policy(torch.ones(1,2)).sum().backward();opt.step();opt.zero_grad()
        original=deepcopy({'model':policy.state_dict(),'optimizer':opt.state_dict(),'rng':capsule.rng()})
        fingerprint=capsule.fingerprint(original)
        first=restore_pair_state(policy,opt,original)
        policy(torch.ones(1,2)).sum().backward();opt.step();opt.zero_grad()
        self.assertEqual(capsule.fingerprint(original),fingerprint)
        second=restore_pair_state(policy,opt,original)
        self.assertEqual(first,second)

    def test_probe_preserves_rng_and_training_mode(self):
        class Policy(torch.nn.Module):
            def predict_action_chunk(self,batch): return torch.rand(1,16,4)
        class Dataset:
            arrays=[{'action':torch.ones(2,4).numpy()}]
            def batch(self,*args):return {}
        import numpy as np
        b=Backend.__new__(Backend);b.policy=Policy();b.indices={'e':0};b.dataset=Dataset()
        b.mean=np.zeros(4);b.std=np.ones(4)
        before=capsule.fingerprint(capsule.rng())
        first=b.predict_raw({'episode_id':'e','frame':0})
        self.assertEqual(before,capsule.fingerprint(capsule.rng()))
        self.assertTrue(b.policy.training)
        self.assertEqual(first,b.predict_raw({'episode_id':'e','frame':0}))

    def test_staging_rejects_traversal(self):
        rows=[{'id':str(i),'files':{k:{'path':'../escape','sha256':'x'} for k in
              ('action','observation.state','observation.images.cam_top','observation.images.cam_side')}} for i in range(120)]
        with self.assertRaises(ValueError):
            training_files({'data':{'expanded_ids':[str(i) for i in range(120)]},'episodes':rows})

    def test_real_tensor_capsule_roundtrip_and_no_overwrite(self):
        b=Backend.__new__(Backend);b.policy=torch.nn.Linear(2,1)
        b.optimizer=torch.optim.AdamW(b.policy.parameters(),lr=1e-4)
        b.policy(torch.ones(1,2)).sum().backward();b.optimizer.step()
        b.arm='uniform';b.step=1;b.recipe={'fixture':True};b.original={'stats':{}}
        b.runtime={'fixture':True}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.pt';b.save(p)
            saved=torch.load(p,map_location='cpu',weights_only=False)
            self.assertEqual(capsule.fingerprint(saved['model']),capsule.fingerprint(b.policy.state_dict()))
            self.assertEqual(capsule.fingerprint(saved['optimizer']),capsule.fingerprint(b.optimizer.state_dict()))
            self.assertFalse(saved['resume_authorized'])
            with self.assertRaises(FileExistsError):b.save(p)


if __name__=='__main__':unittest.main()
