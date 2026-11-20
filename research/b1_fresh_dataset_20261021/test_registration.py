"""Actual metadata checks; no root generation, model, optimizer or native call."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import registration

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
ORIGINAL=ROOT/'reports/branch1_b1_1_api_20261021/packet_v2/science/FRESH120_ROOT_REGISTRY.json'
REGISTERED=HERE/'MERGED_EVALUATION_REGISTRATION.json'


class RegistrationCases(unittest.TestCase):
    def test_actual_merged_roots_and_original_priority(self):
        value=registration.validate(registration.read(REGISTERED),registration.read(ORIGINAL))
        self.assertEqual(value['registered_roots'],list(range(944000,944133)))
        self.assertEqual(value['development_roots'],list(range(941000,941020)))
        self.assertEqual(value['confirmation_roots'],list(range(942000,942040)))
        e=registration.experiment(value,'b1_fresh120_fixed_dose_v1')
        self.assertEqual([(r['dose'],r['seed']) for r in e['model_order']],[(dose,seed) for seed in (886101,886102,886103) for dose in (30,120)])
        self.assertFalse(value['native_execution_authorized'])

    def test_self_consistent_wrong_roots_priority_and_outcome_selection_refused(self):
        original=registration.read(ORIGINAL);actual=registration.read(REGISTERED)
        for key,changed in [('development_roots',list(range(945000,945020))),
            ('base30_priority',list(reversed(actual['base30_priority']))),('model_outcomes_used_for_selection',True)]:
            bad=deepcopy(actual);bad[key]=changed;bad['contract_id']=registration.digest({k:v for k,v in bad.items() if k!='contract_id'})
            with self.subTest(key=key),self.assertRaises(ValueError):registration.validate(bad,original)

    def test_actual_export_plan_must_consume_registered_bytes_and_model_matrix(self):
        value=registration.read(REGISTERED);original=registration.read(ORIGINAL)
        with tempfile.TemporaryDirectory(dir=HERE,prefix='registration_fixture_') as tmp:
            base=Path(tmp);p=base/'registration.json';p.write_bytes(REGISTERED.read_bytes())
            plan=dict(evaluation_registration_ref=dict(path=p.name,bytes=p.stat().st_size,sha256=registration.sha(p)),
                experiment=registration.experiment(value,'b1_fresh120_fixed_dose_v1'))
            registration.for_export(base/'plan.json',plan,ORIGINAL,original)
            bad=deepcopy(plan);bad['experiment']['confirmation_roots']=list(range(946000,946040))
            with self.assertRaises(ValueError):registration.for_export(base/'plan.json',bad,ORIGINAL,original)
            p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaises(ValueError):registration.for_export(base/'plan.json',plan,ORIGINAL,original)


if __name__=='__main__':unittest.main()
