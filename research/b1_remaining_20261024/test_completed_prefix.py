import copy
import json
from pathlib import Path
import tempfile
import unittest
from .completed_prefix import verify,sha,execution_order,validate_campaign,ORDER

ROOT=Path(__file__).resolve().parents[2]


class CompletedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.acceptance=ROOT/'reports/b1_confirmed_bootstrap_20261024/run001/FINAL_ACCEPTANCE_RECOVERED.json'
        self.archive=ROOT/'.runtime/b1_confirmed_bootstrap_20261024/private_run001/STUDENT_RESULT.tar'
        self.registration=json.loads((ROOT/'reports/branch1_fresh120_prepare_20261023/candidate_r3/PREP_CONFIG.json').read_text())['export_policy']

    def proof(self):return verify(self.acceptance,self.archive,sha(self.acceptance),self.registration)

    def test_actual_first_model_does_not_manufacture_new_progress(self):
        p=self.proof()
        self.assertEqual(p['historical_formal_updates'],10000)
        self.assertEqual(p['new_run_optimizer_updates'],0)
        self.assertEqual(p['new_run_completed'],[])
        self.assertEqual(execution_order(p,['dose120_seed886101']),[ORDER[1]])

    def test_replay_or_skip_or_added_models_rejected(self):
        p=self.proof()
        for ids in ([ORDER[0]['id']],[ORDER[2]['id']],[x['id'] for x in ORDER[1:]]):
            with self.assertRaises(ValueError):execution_order(p,ids)

    def test_fabricated_local_progress_rejected(self):
        p=self.proof();p['new_run_completed']=[ORDER[0]]
        with self.assertRaises(ValueError):execution_order(p,[ORDER[1]['id']])

    def test_changed_frozen_acceptance_rejected(self):
        with self.assertRaises(ValueError):verify(self.acceptance,self.archive,'0'*64,self.registration)

    def test_unreleased_or_cross_vm_evidence_rejected(self):
        actual=json.loads(self.acceptance.read_text())
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            for key,value in [('status','RELEASE_UNKNOWN'),('endpoint','another-vm')]:
                changed=copy.deepcopy(actual);changed['release'][key]=value
                p=Path(folder)/(key+'.json');p.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):verify(p,self.archive,sha(p),self.registration)

    def test_reordered_scientific_matrix_rejected(self):
        r=copy.deepcopy(self.registration);r['experiment']['model_order'].reverse()
        with self.assertRaises(ValueError):verify(self.acceptance,self.archive,sha(self.acceptance),r)

    def test_actual_campaign_rejects_external_counts_and_negative_index(self):
        for campaign in [dict(next_index=-1,completed=[],spent={}),
                dict(next_index=0,completed=[dict(model=ORDER[0])],spent={}),
                dict(next_index=0,completed=[],spent={ORDER[0]['id']:400}),
                dict(next_index=True,completed=[],spent={})]:
            with self.assertRaises(ValueError):validate_campaign(campaign,[ORDER[1]],'train')

    def test_resume_can_preserve_only_its_own_elapsed_work(self):
        campaign=dict(next_index=0,completed=[],spent={ORDER[1]['id']:12.3})
        validate_campaign(campaign,[ORDER[1]],'resume')
        with self.assertRaises(ValueError):validate_campaign(campaign,[ORDER[1]],'train')
