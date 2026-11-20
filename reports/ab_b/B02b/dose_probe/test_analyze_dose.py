"""Three focused counterexample fixtures for the independent dose conclusion."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze_dose as subject


class IndependentDoseFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[6]
        cls.runtime = root / ".runtime/ab_b_local_20261110/dose_probe_001"
        cls.spec = subject.read(cls.runtime / "CONTRACT_FROZEN.json")

    def test_1500_both_seeds_only_and_incomplete(self):
        rows = []
        for i,seed in enumerate((954111001,954111002),1):
            points = [dict(cumulative_updates=dose,fit=dict(partitions={
                "train":dict(physical_xy_mae_mm=train),"validation":dict(physical_xy_mae_mm=valid)}))
                for dose,train,valid in ((1000,4.,4.),(1250,2.,2.),(1500,3.,3.8))]
            rows.append(dict(id=f"fte256-s{i}",seed=seed,status="COMPLETE",dose_points=points))
        rule = self.spec["decision_rule"]
        self.assertEqual(subject.decide(rows,rule)["decision"],rule["positive"])
        rows[1]["dose_points"][-1]["fit"]["partitions"]["validation"]["physical_xy_mae_mm"] = 3.81
        self.assertEqual(subject.decide(rows,rule)["decision"],rule["otherwise"])
        rows[1]["dose_points"][-1]["fit"]["partitions"]["validation"]["physical_xy_mae_mm"] = 3.7
        rows[1]["dose_points"][-1]["fit"]["partitions"]["train"]["physical_xy_mae_mm"] = 4.01
        self.assertEqual(subject.decide(rows,rule)["decision"],rule["otherwise"])
        rows[1]["dose_points"].pop()
        self.assertEqual(subject.decide(rows,rule)["decision"],rule["unknown"])

    def test_actual_parent_subset_rejects_self_consistent_substitution(self):
        result,rngs = subject.parents(self.spec,self.runtime)
        self.assertEqual(result["endpoints_verified"],6)
        self.assertIn("fte256-s1",rngs)
        changed = copy.deepcopy(self.spec)
        changed["readout_sources"][0]["endpoints"][0]["checkpoint"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"exact original parents"):
            subject.parents(changed,self.runtime)

    def test_child_state_rejects_parent_budget_rewrite_and_missing_moment(self):
        spec = self.spec
        source = spec["readout_sources"][0]
        endpoint = source["endpoints"][0]
        train = np.arange(945,dtype=np.int64)
        cumulative = 1250
        rng = np.random.default_rng(endpoint["seed"])
        permutation = rng.permutation(train)
        epochs,cursor = divmod(cumulative*16,len(train))
        for _ in range(epochs):
            permutation = rng.permutation(train)
        shapes = {f"head.{layer}.{part}":shape for layer,weight,bias in (
            (0,(256,266),(256,)),(1,(256,),(256,)),(3,(256,256),(256,)),
            (4,(256,),(256,)),(6,(12,256),(12,))) for part,shape in (("weight",weight),("bias",bias))}
        parameters = {name:torch.zeros(shape) for name,shape in shapes.items()}
        optimizer = torch.optim.AdamW([torch.nn.Parameter(v) for v in parameters.values()],lr=3e-4,weight_decay=0.).state_dict()
        optimizer["state"] = {i:dict(step=torch.tensor(float(cumulative)),exp_avg=torch.zeros_like(v),exp_avg_sq=torch.zeros_like(v))
                              for i,v in enumerate(parameters.values())}
        payload = dict(schema="ab-b-dose-child-training-v1",binding=subject.child_binding(spec,source,endpoint,train),
            step=250,child_step=250,cumulative_step=cumulative,additional_presentations=4000,presentations=20000,
            loss=.01,frozen_fingerprint=endpoint["frozen_fingerprint"],sampler_permutation=permutation,sampler_cursor=cursor,
            numpy_rng=rng.bit_generator.state,torch_cpu_rng=torch.zeros(5056,dtype=torch.uint8),
            torch_cuda_rng=[torch.zeros(5056,dtype=torch.uint8)],trainable=parameters,optimizer=optimizer)
        parent_rng = dict(cpu=dict(shape=[5056]),cuda=[dict(shape=[5056])])
        subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)
        payload["binding"]["parent_binding"]["total_updates"] = 1500
        with self.assertRaisesRegex(ValueError,"immutable parent binding"):
            subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)
        payload["binding"]["parent_binding"]["total_updates"] = 1000
        del payload["optimizer"]["state"][0]["exp_avg"]
        with self.assertRaisesRegex(ValueError,"moments/step"):
            subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)
        payload["optimizer"]["state"][0]["exp_avg"] = torch.zeros_like(next(iter(parameters.values())))
        payload["sampler_cursor"] += 1
        with self.assertRaisesRegex(ValueError,"sampler"):
            subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)


if __name__ == "__main__":
    unittest.main()
