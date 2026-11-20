"""CPU evidence: production four parent steps, then two explicit lower-rate steps."""
import copy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PRODUCTION = HERE.parents[3] / "research/ab_b"
# Isolated package routes only these exact local module files; no global install.
package = types.ModuleType("lr_fixture_ab_b")
package.__path__ = [str(PRODUCTION), str(HERE)]
sys.modules[package.__name__] = package
training = __import__(package.__name__+".bottleneck_training", fromlist=["*"])
dose = __import__(package.__name__+".lr_training", fromlist=["*"])


OriginalAdamW = torch.optim.AdamW


class ReferenceScheduleAdamW(OriginalAdamW):
    """Test-only reference schedule: steps1–4 at3e-4; steps5–6 at3e-5."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.reference_steps=0

    def step(self,*args,**kwargs):
        for group in self.param_groups:
            group["lr"] = 3e-4 if self.reference_steps < 4 else 3e-5
        result=super().step(*args,**kwargs)
        self.reference_steps+=1
        return result


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a,b)
    if isinstance(a, np.ndarray):
        return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(3,3).requires_grad_(False)
        self.head = nn.Linear(3,12)
        self.dropout = nn.Dropout(.2)
        self.register_buffer("minimum",torch.tensor([.075,-.17]))
        self.register_buffer("span",torch.tensor([.315,.34]))

    def forward_cached(self,features,states):
        x = torch.stack((features[:,0,0,0,0,0],states[:,0,0],states[:,1,1]),dim=1)
        return self.head(self.dropout(self.frozen(x))).reshape(-1,6,2)


class Continuation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        generator=torch.Generator().manual_seed(31)
        self.data=dict(features=torch.randn((37,2,2,512,1,1),generator=generator),
                       states=torch.randn((37,2,5),generator=generator),
                       labels=torch.rand((37,6,2),generator=generator)*.2)
        self.indices=list(range(37))
        self.parent_identity=dict(contract_id="parent",input_sha256="input",arm="FTE256",seed=19)
        self.temporary=tempfile.TemporaryDirectory(prefix="lr-fixture-",dir=HERE.parents[4])
        self.root=Path(self.temporary.name)

    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to(HERE.parents[4].resolve()))
        self.temporary.cleanup()

    def model(self):
        torch.manual_seed(11)
        return Toy()

    def parent(self):
        model=self.model()
        result=training.train_endpoint(model,self.data,self.indices,self.root/"parent",self.parent_identity,
                                       total_updates=4,checkpoint_every=4)
        return Path(result["checkpoint_path"]).read_bytes()

    def identity(self,body):
        return dict(contract_id="child",parent_source_contract_id="parent",input_sha256="input",arm="FTE256",seed=19,
                    parent_checkpoint_proof=dose.bytes_proof(body))

    def child(self,body,directory,**options):
        return dose.continue_endpoint(self.model(),self.data,self.indices,body,self.identity(body),directory,
            expected_parent_updates=4,total_additional_updates=2,checkpoint_every=1,**options)

    def test_lower_rate_child_matches_explicit_reference_schedule(self):
        body=self.parent()
        unchanged=dose.bytes_proof(body)
        result=self.child(body,self.root/"child")
        with patch.object(torch.optim,"AdamW",ReferenceScheduleAdamW):
            continuous=training.train_endpoint(self.model(),self.data,self.indices,self.root/"continuous",self.parent_identity,
                                               total_updates=6,checkpoint_every=6)
        a=torch.load(result["checkpoint_path"],weights_only=False)
        b=torch.load(continuous["checkpoint_path"],weights_only=False)
        for key in ("trainable","optimizer","sampler_permutation","sampler_cursor","numpy_rng",
                    "torch_cpu_rng","torch_cuda_rng","presentations","loss","frozen_fingerprint"):
            self.assertTrue(equal(a[key],b[key]),key)
        self.assertEqual(a["child_step"],2)
        self.assertEqual(a["cumulative_step"],6)
        self.assertEqual(a["schema"],"ab-b-lr-child-training-v1")
        self.assertEqual(a["binding"]["lr"],3e-5)
        self.assertEqual(a["binding"]["parent_binding"]["lr"],3e-4)
        self.assertEqual(dose.bytes_proof(body),unchanged)
        self.assertEqual(torch.load(io.BytesIO(body),weights_only=False)["binding"]["total_updates"],4)
        self.assertEqual(torch.load(io.BytesIO(body),weights_only=False)["binding"]["lr"],3e-4)

    def test_reject_changed_parent_pin_and_binding(self):
        body=self.parent()
        identity=self.identity(body)
        identity["parent_checkpoint_proof"]["sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"pin differs"):
            dose.continue_endpoint(self.model(),self.data,self.indices,body,identity,self.root/"wrong",expected_parent_updates=4)
        identity=self.identity(body)
        identity["parent_source_contract_id"]="different"
        with self.assertRaisesRegex(ValueError,"parent binding"):
            dose.continue_endpoint(self.model(),self.data,self.indices,body,identity,self.root/"wrong",expected_parent_updates=4)
        altered=torch.load(io.BytesIO(body),weights_only=False)
        altered["binding"]["lr"]=3e-5
        stream=io.BytesIO()
        torch.save(altered,stream)
        altered_body=stream.getvalue()
        with self.assertRaisesRegex(ValueError,"parent binding"):
            dose.continue_endpoint(self.model(),self.data,self.indices,altered_body,self.identity(altered_body),
                                   self.root/"wrong",expected_parent_updates=4)

    def test_explicit_child_resume_matches_continuous_child(self):
        body=self.parent()
        full=self.child(body,self.root/"full")
        stop=self.root/"STOP"
        def boundary(step,path):
            # A readout using RNG must not alter subsequent optimizer stream.
            torch.rand(17)
            if step==1:
                stop.write_text("pause",encoding="utf8")
        paused=self.child(body,self.root/"resume",stop_path=stop,on_boundary=boundary)
        self.assertEqual(paused["status"],"PAUSED")
        self.assertEqual(paused["child_step"],1)
        stop.unlink()
        resumed=self.child(body,self.root/"resume",resume_path=paused["checkpoint_path"],stop_path=stop)
        self.assertTrue(equal(torch.load(full["checkpoint_path"],weights_only=False),
                              torch.load(resumed["checkpoint_path"],weights_only=False)))
        changed=self.identity(body)
        changed["contract_id"]="new-child"
        with self.assertRaisesRegex(ValueError,"resume binding"):
            dose.continue_endpoint(self.model(),self.data,self.indices,body,changed,self.root/"resume",expected_parent_updates=4,
                total_additional_updates=2,checkpoint_every=1,resume_path=paused["checkpoint_path"])
        altered=torch.load(paused["checkpoint_path"],weights_only=False)
        altered["optimizer"]["param_groups"][0]["lr"]=3e-4
        altered_path=self.root/"altered_child_rate.pt"
        torch.save(altered,altered_path)
        with self.assertRaisesRegex(ValueError,"saved AdamW learning rate"):
            self.child(body,self.root/"resume",resume_path=altered_path)


if __name__=="__main__":
    unittest.main()
