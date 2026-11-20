"""Three focused counterexample fixtures for the independent dose conclusion."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze_lr as subject


class IndependentLearningRateFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[6]
        cls.runtime = root / ".runtime/ab_b_local_20261110/learning_rate_probe_001"
        cls.spec = subject.read(cls.runtime / "CONTRACT_FROZEN.json")

    def test_1500_three_gates_and_missingness(self):
        rows = []
        controls = []
        for i,seed in enumerate((954111001,954111002),1):
            points = [dict(cumulative_updates=dose,fit=dict(partitions={
                "train":dict(physical_xy_mae_mm=train),"validation":dict(physical_xy_mae_mm=valid)}))
                for dose,train,valid in ((1000,4.,4.),(1250,2.,2.),(1500,3.,3.8))]
            rows.append(dict(id=f"fte256-s{i}",seed=seed,status="COMPLETE",dose_points=points))
            controls.append(dict(id=f"fte256-s{i}",seed=seed,final_fit=dict(partitions={"validation":dict(physical_xy_mae_mm=4.)})))
        rule = self.spec["decision_rule"]
        self.assertEqual(subject.decide(rows,rule,controls)["decision"],rule["positive"])
        final = rows[1]["dose_points"][-1]["fit"]["partitions"]
        final["validation"]["physical_xy_mae_mm"] = 3.81
        self.assertEqual(subject.decide(rows,rule,controls)["decision"],rule["otherwise"])
        # Candidate can beat a poor constant control yet regress its own parent.
        controls[1]["final_fit"]["partitions"]["validation"]["physical_xy_mae_mm"] = 6.
        final["validation"]["physical_xy_mae_mm"] = 4.01
        self.assertEqual(subject.decide(rows,rule,controls)["decision"],rule["otherwise"])
        final["validation"]["physical_xy_mae_mm"] = 3.7
        final["train"]["physical_xy_mae_mm"] = 4.01
        self.assertEqual(subject.decide(rows,rule,controls)["decision"],rule["otherwise"])
        rows[1]["dose_points"].pop()
        self.assertEqual(subject.decide(rows,rule,controls)["decision"],rule["unknown"])

    def test_actual_parent_and_fixed_control_provenance(self):
        result,_ = subject.parents(self.spec,self.runtime)
        self.assertEqual(result["endpoints_verified"],6)
        subject.matched_control(self.spec,self.runtime)
        changed = copy.deepcopy(self.spec)
        changed["readout_sources"][0]["endpoints"][0]["checkpoint"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"exact original parents"):
            subject.parents(changed,self.runtime)
        changed = copy.deepcopy(self.spec)
        changed["matched_constant_control"]["endpoints"][0]["final_fit"]["partitions"]["validation"]["physical_xy_mae_mm"] *= .9
        with self.assertRaisesRegex(ValueError,"endpoint values"):
            subject.matched_control(changed,self.runtime)
        changed = copy.deepcopy(self.spec)
        changed["matched_constant_control"]["audit"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"control bytes"):
            subject.matched_control(changed,self.runtime)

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
        optimizer = torch.optim.AdamW([torch.nn.Parameter(v) for v in parameters.values()],lr=3e-5,weight_decay=0.).state_dict()
        optimizer["state"] = {i:dict(step=torch.tensor(float(cumulative)),exp_avg=torch.zeros_like(v),exp_avg_sq=torch.zeros_like(v))
                              for i,v in enumerate(parameters.values())}
        payload = dict(schema="ab-b-lr-child-training-v1",binding=subject.child_binding(spec,source,endpoint,train),
            step=250,child_step=250,cumulative_step=cumulative,additional_presentations=4000,presentations=20000,
            loss=.01,frozen_fingerprint=endpoint["frozen_fingerprint"],sampler_permutation=permutation,sampler_cursor=cursor,
            numpy_rng=rng.bit_generator.state,torch_cpu_rng=torch.zeros(5056,dtype=torch.uint8),
            torch_cuda_rng=[torch.zeros(5056,dtype=torch.uint8)],trainable=parameters,optimizer=optimizer)
        parent_rng = dict(cpu=dict(shape=[5056]),cuda=[dict(shape=[5056])])
        subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)
        self.assertEqual(payload["binding"]["parent_binding"]["lr"],3e-4)
        payload["optimizer"]["param_groups"][0]["lr"] = 3e-4
        with self.assertRaisesRegex(ValueError,"AdamW recipe"):
            subject.check_child(payload,spec,source,endpoint,train,250,parent_rng)
        payload["optimizer"]["param_groups"][0]["lr"] = 3e-5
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
