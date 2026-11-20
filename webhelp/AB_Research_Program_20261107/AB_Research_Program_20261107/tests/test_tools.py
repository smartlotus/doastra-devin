"""SYNTHETIC engineering tests only. Never import this file into scientific tables."""
import copy
import hashlib
import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import check_contract as cc
import paired_stats as ps
import preflight_inventory as inv
from plan_alignment import Plan, select_plan
from tolerance_objective import finite_set_terms


class PairedStatsTests(unittest.TestCase):
    def test_wilson_zero(self):
        lo,hi=ps.wilson(0,100); self.assertAlmostEqual(lo,0);self.assertAlmostEqual(hi,.0369935,places=6)
    def test_wilson_full(self):
        lo,hi=ps.wilson(100,100);self.assertAlmostEqual(hi,1);self.assertGreater(lo,.96)
    def test_wilson_symmetry(self):
        a,b=ps.wilson(30,100);c,d=ps.wilson(70,100);self.assertAlmostEqual(a,1-d);self.assertAlmostEqual(b,1-c)
    def test_wilson_rejects_invalid(self):
        for args in [(1,0),(3,2),(-1,2),(True,2),(1.0,2)]:
            with self.subTest(args=args),self.assertRaises(ValueError):ps.wilson(*args)
    def test_mcnemar_exact(self):self.assertAlmostEqual(ps.exact_mcnemar(0,12),.00048828125,places=13)
    def test_mcnemar_symmetric(self):self.assertAlmostEqual(ps.exact_mcnemar(3,17),ps.exact_mcnemar(17,3))
    def test_mcnemar_no_discordance(self):self.assertEqual(ps.exact_mcnemar(0,0),1)
    def test_mcnemar_large_balance(self):self.assertAlmostEqual(ps.exact_mcnemar(500,500),1,places=8)
    def test_mcnemar_invalid(self):
        with self.assertRaises(ValueError):ps.exact_mcnemar(-1,3)
    def test_missing_complete(self):
        r=ps.missing_bounds([1,1,0],[0,1,0]);self.assertEqual(r['difference_lower'],1/3);self.assertEqual(r['difference_upper'],1/3)
    def test_missing_all_unknown(self):
        r=ps.missing_bounds([None,None],[None,None]);self.assertEqual((r['difference_lower'],r['difference_upper']),(-1,1))
    def test_missing_one_side(self):
        r=ps.missing_bounds([None,1],[1,None]);self.assertEqual((r['difference_lower'],r['difference_upper']),(-.5,.5))
    def test_missing_invalid(self):
        for a,b in [([],[]),([1],[1,0]),([2],[0])]:
            with self.subTest(a=a),self.assertRaises(ValueError):ps.missing_bounds(a,b)
    def test_power_table(self):self.assertEqual([r['approximate_roots'] for r in ps.planning_table()['rows']],[157,628,314,1255])
    def test_power_invalid(self):
        with self.assertRaises(ValueError):ps.approximate_planning_n(.1,.2)


class InventoryTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_text_hashed_unchanged(self):
        p=self.root/'a.md';p.write_text('known input');before=p.read_bytes()
        r=inv.inventory(self.root,[{'id':'TEST','path':'a.md'}]);self.assertEqual(r['gaps'],0)
        self.assertEqual(p.read_bytes(),before);self.assertEqual(r['rows'][0]['sha256'],hashlib.sha256(before).hexdigest())
    def test_missing(self):self.assertEqual(inv.inventory(self.root,[{'id':'T','path':'missing.md'}])['rows'][0]['status'],'MISSING')
    def test_denied_traversal(self):self.assertEqual(inv.inventory(self.root,[{'id':'T','path':'../escape.md'}])['rows'][0]['status'],'DENIED_OR_UNREADABLE')
    def test_denied_secret(self):self.assertEqual(inv.inventory(self.root,[{'id':'T','path':'credentials/a.json'}])['rows'][0]['status'],'DENIED_OR_UNREADABLE')
    def test_large_not_partial_hash(self):
        (self.root/'big.txt').write_bytes(b'0'*(inv.MAX_TEXT_BYTES+1));r=inv.inventory(self.root,[{'id':'T','path':'big.txt'}])
        self.assertEqual(r['rows'][0]['status'],'SKIPPED_TOO_LARGE_NOT_HASHED');self.assertNotIn('sha256',r['rows'][0])
    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'outside.md';p.write_text('outside');(self.root/'link.md').symlink_to(p)
            self.assertEqual(inv.inventory(self.root,[{'id':'T','path':'link.md'}])['rows'][0]['status'],'DENIED_OR_UNREADABLE')
    def test_no_overwrite(self):
        dest=self.root/'out/result.json';inv.write_new({'test':1},dest,self.root/'out')
        with self.assertRaises(FileExistsError):inv.write_new({'test':2},dest,self.root/'out')
        self.assertEqual(json.loads(dest.read_text()),{'test':1})
    def test_output_escape(self):
        with self.assertRaises(ValueError):inv.write_new({},self.root/'other.json',self.root/'out')


class ContractTests(unittest.TestCase):
    def setUp(self):self.a=json.loads((ROOT/'contracts/A_CONTRACT_TEMPLATE.json').read_text())
    def test_both_templates_structural(self):
        for name in ['A','B']:
            d=json.loads((ROOT/f'contracts/{name}_CONTRACT_TEMPLATE.json').read_text());self.assertEqual(cc.structural_errors(d),[])
    def test_both_templates_block_launch(self):
        for name in ['A','B']:
            d=json.loads((ROOT/f'contracts/{name}_CONTRACT_TEMPLATE.json').read_text());self.assertGreater(len(cc.launch_errors(d)),10)
    def test_unknown_replay_forbidden(self):
        self.a['stopping']['unknown_replay_allowed']=True;self.assertTrue(cc.structural_errors(self.a))
    def test_extra_key_rejected(self):self.a['permission_override']=True;self.assertTrue(cc.structural_errors(self.a))
    def test_hash_format_rejected(self):self.a['inputs'][0]['sha256']='fake';self.assertTrue(cc.structural_errors(self.a))
    def test_missing_dependency_fields(self):del self.a['budget']['controls'];self.assertTrue(cc.structural_errors(self.a))
    def _frozen_fixture(self, root):
        d=copy.deepcopy(self.a);now=datetime.now(timezone.utc)
        p=root/'test_receipt.json';p.write_text('{"TEST_ONLY":true}');h=hashlib.sha256(p.read_bytes()).hexdigest()
        d.update(status='FROZEN',execution_enabled=True)
        d['authority'].update(approval_scope='BOUNDED_STAGE_APPROVED',resource_approval_record='TEST_ONLY')
        d['novelty'].update(verdict='DISTINCT_TESTABLE_CANDIDATE',review_path=p.name,review_sha256=h)
        d['source'].update(working_tree_manifest=p.name,manifest_sha256=h)
        for x in d['inputs']:x.update(path='test_model_reference',sha256=h,status='HASH_VERIFIED')
        d['design'].update(split_manifest=p.name,split_manifest_sha256=h,confirm_sealed=True,inference_plan='TEST_ONLY',baseline_qualification_record='TEST_ONLY')
        d['budget'].update(limits_are_proposals=False,wall_deadline_utc=(now+timedelta(minutes=30)).isoformat())
        d['resources'].update(owner_id='TEST_ONLY',lease_id='TEST_ONLY',hardware='TEST_ONLY',precision='TEST_ONLY',physical_storage_id='TEST_ONLY',proof_path=p.name,proof_sha256=h,observed_at_utc=now.isoformat(),expires_at_utc=(now+timedelta(hours=1)).isoformat(),free_bytes=20*1024**3,existing_worker_conflict=False,provider_release_known=True)
        d['validations'].update(code_qualified=True,restore_qualified=True,action_interface_qualified=True,truth_leakage_test_passed=True,qualification_receipt=p.name,receipt_sha256=h)
        d['stopping']['stop_file']='new_run/STOP'
        return d,now
    def test_frozen_document_only_fixture(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d,now=self._frozen_fixture(root);self.assertEqual(cc.launch_errors(d,root,now),[])
    def test_stale_proof_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d,now=self._frozen_fixture(root);d['resources']['observed_at_utc']=(now-timedelta(hours=2)).isoformat()
            self.assertTrue(any('stale' in x for x in cc.launch_errors(d,root,now)))
    def test_receipt_tamper_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d,now=self._frozen_fixture(root);(root/'test_receipt.json').write_text('changed')
            self.assertTrue(any('hash mismatch' in x for x in cc.launch_errors(d,root,now)))
    def test_stop_exists_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d,now=self._frozen_fixture(root);(root/'new_run').mkdir();(root/'new_run/STOP').touch()
            self.assertIn('STOP file exists: do not launch',cc.launch_errors(d,root,now))
    def test_output_reserve_additive(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d,now=self._frozen_fixture(root);d['resources']['free_bytes']=9*1024**3
            self.assertTrue(any('storage cannot' in x for x in cc.launch_errors(d,root,now)))


class AlignmentTests(unittest.TestCase):
    def test_aligned_old_tail(self):
        p=Plan('old',10,10,((1.,1.),(2.,2.),(3.,3.)));self.assertEqual(p.target_at(12),(3.,3.))
    def test_future_unavailable(self):
        p=Plan('new',10,12,((1.,1.),(2.,2.),(3.,3.)));self.assertFalse(p.legal_at(11));self.assertEqual(p.target_at(12),(3.,3.))
    def test_no_last_action_repeat(self):
        p=Plan('p',0,0,((1.,1.),))
        with self.assertRaises(ValueError):p.target_at(1)
    def test_forced_new(self):
        old=Plan('old',0,0,((1.,1.),));new=Plan('new',1,1,((2.,2.),))
        p,r=select_plan(old,new,1,False);self.assertEqual(p,new);self.assertEqual(r,'FORCED_NO_LEGAL_OLD')
    def test_continue_not_new_lane(self):
        old=Plan('old',0,0,((1.,1.),(3.,3.)));new=Plan('new',1,1,((9.,9.),))
        p,r=select_plan(old,new,1,False);self.assertEqual(p.target_at(1),(3.,3.))
    def test_no_plan(self):
        with self.assertRaises(ValueError):select_plan(None,None,0,False)
    def test_nan_rejected(self):
        with self.assertRaises(ValueError):Plan('p',0,0,((math.nan,0.),))
    def test_negative_time_rejected(self):
        with self.assertRaises(ValueError):Plan('p',-1,0,((1.,1.),))


class ToleranceTests(unittest.TestCase):
    def test_empty_positive_not_success(self):
        r=finite_set_terms([0.,0.],[],[[1.,1.]],[1.,1.]);self.assertIsNone(r['positive_distance']);self.assertFalse(r['control_success_certified'])
    def test_only_positive(self):
        r=finite_set_terms([0.,0.],[[1.,1.]],[],[1.,1.]);self.assertEqual(r['positive_distance'],2);self.assertEqual(r['negative_hinge'],0)
    def test_negative_hinge(self):
        r=finite_set_terms([0.,0.],[[1.,1.]],[[0.,0.]],[1.,1.],.1);self.assertAlmostEqual(r['negative_hinge'],2.1)
    def test_nearest_not_mean(self):
        r=finite_set_terms([0.,0.],[[1.,1.],[-1.,-1.]],[],[1.,1.]);self.assertEqual(r['positive_distance'],2)
    def test_dimensions(self):
        with self.assertRaises(ValueError):finite_set_terms([0.,0.],[[1.]],[],[1.,1.])
    def test_scale(self):
        with self.assertRaises(ValueError):finite_set_terms([0.,0.],[[1.,1.]],[],[0.,1.])


if __name__=='__main__':unittest.main(verbosity=2)
