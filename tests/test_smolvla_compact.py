"""Recovery tests for the actual compact storage and exact sampler primitives."""
import copy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from research.smolvla_compact.storage import CompactStore,ExactSampler,frozen_manifest,rng_state,restore_rng,trainable_state
from research.smolvla_compact.worker import recursive_hash

ROOT=Path(__file__).resolve().parents[1]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.frozen=torch.nn.Parameter(torch.ones(2),requires_grad=False)
        self.live=torch.nn.Linear(2,2)


def update(model,optimizer,scheduler,sampler):
    x=torch.tensor([[float(sampler.peek()),random.random()+float(np.random.rand())]])+torch.randn(1,2)
    loss=model.live(x).square().mean();optimizer.zero_grad();loss.backward();optimizer.step();scheduler.step();sampler.commit()
    return float(loss)


class CompactTests(unittest.TestCase):
    def directory(self):
        root=ROOT/'.runtime/smolvla_compact_cpu_tests';root.mkdir(parents=True,exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def setup_model(self):
        random.seed(73);np.random.seed(73);torch.manual_seed(73)
        model=Tiny();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:1/(1+i))
        return model,optimizer,scheduler,ExactSampler([1,3,7,11])

    def test_real_storage_optimizer_sampler_rng_resume_equivalence_cpu(self):
        with self.directory() as directory:
            model,opt,sched,sampler=self.setup_model();frozen=frozen_manifest(model)
            store=CompactStore(directory,'contract',{'base':'immutable'},frozen)
            update(model,opt,sched,sampler)
            receipt=store.recovery(store.payload(model,opt,sched,sampler,1,{'attempts':1}),0)
            expected_loss=update(model,opt,sched,sampler)
            expected=recursive_hash({'weights':trainable_state(model),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'sampler':sampler.state_dict()})
            restored_model,restored_opt,restored_sched,restored_sampler=self.setup_model()
            step,budget=store.restore(store.load(receipt),restored_model,restored_opt,restored_sched,restored_sampler)
            actual_loss=update(restored_model,restored_opt,restored_sched,restored_sampler)
            actual=recursive_hash({'weights':trainable_state(restored_model),'optimizer':restored_opt.state_dict(),'scheduler':restored_sched.state_dict(),'sampler':restored_sampler.state_dict()})
            self.assertEqual(step,1);self.assertEqual(budget,{'attempts':1});self.assertEqual(expected_loss,actual_loss);self.assertEqual(expected,actual)
            self.assertNotIn('frozen',store.load(receipt)['trainable'])

    def test_interrupted_new_archive_preserves_both_committed_generations(self):
        with self.directory() as directory:
            model,opt,sched,sampler=self.setup_model();store=CompactStore(directory,'contract',{'base':'immutable'},frozen_manifest(model))
            first=store.recovery(store.payload(model,opt,sched,sampler,0,{}),0)
            update(model,opt,sched,sampler)
            second=store.recovery(store.payload(model,opt,sched,sampler,1,{}),1)
            first_bytes=(Path(directory)/first['file']).read_bytes();second_bytes=(Path(directory)/second['file']).read_bytes()
            with patch('torch.save',side_effect=OSError('injected partial write')):
                with self.assertRaises(OSError):store.recovery(store.payload(model,opt,sched,sampler,2,{}),2)
            self.assertEqual((Path(directory)/first['file']).read_bytes(),first_bytes)
            self.assertEqual((Path(directory)/second['file']).read_bytes(),second_bytes)
            self.assertEqual(store.load(second)['step'],1)

    def test_wrong_base_frozen_or_sampler_rejected(self):
        with self.directory() as directory:
            model,opt,sched,sampler=self.setup_model();store=CompactStore(directory,'contract',{'base':'a'},frozen_manifest(model))
            receipt=store.recovery(store.payload(model,opt,sched,sampler,0,{}),0)
            wrong=CompactStore(directory,'contract',{'base':'b'},store.frozen)
            with self.assertRaises(ValueError):wrong.load(receipt)
            model.frozen.data+=1
            with self.assertRaises(ValueError):store.restore(store.load(receipt),model,opt,sched,sampler)
            with self.assertRaises(ValueError):ExactSampler([1,2]).load_state_dict({'indices':[2,1],'cursor':0})


if __name__=='__main__':unittest.main()
