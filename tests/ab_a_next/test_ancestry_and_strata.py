"""Concrete missing-family regression andprospective factorization checks."""
import copy
import importlib
import json
from pathlib import Path
import sys
import time
import unittest
from collections import Counter

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
a=importlib.import_module('ancestry_exclusions');s=importlib.import_module('prospective_strata')


class AncestryTests(unittest.TestCase):
    def test_real_frozen_reference_chain_closes_missing_exposed_family(self):
        report=a.collect(TASK)
        self.assertTrue(report['enumerated_contract_reference_closure_complete'])
        self.assertEqual(report['newly_added_root_family_seeds'],[20292005])
        self.assertTrue(a.covered(20292005,report['reset_family_exclusion_ranges']))
        self.assertIn('7140c2d9d661691684ae443739f249c2c0de24e2e4d33a0caa9b459392ef375e',report['declared_initial_hashes_encoding_not_promoted'])
        self.assertEqual(len(report['preserved_UNKNOWN_ids']),2);self.assertEqual(report['current_B_reserved_seeds'],list(range(955113001,955113007)))
        self.assertFalse(report['inputs_pinned']);self.assertFalse(report['allphysicalcomplete'])
    def test_outcomes_and_numeric_state_counts_are_not_ancestry(self):
        row=dict(id='knowncut',seed=7,source_run='old/evaluation',initial_state_sha256='a'*64,success=True,loss=1.)
        left=a.state_identities(dict(states=[row]));changed=copy.deepcopy(row);changed.update(success=False,loss=-100.)
        self.assertEqual(left,a.state_identities(dict(states=[changed])))
        self.assertEqual(a.state_identities(dict(states=800)),[])
        with self.assertRaises(ValueError):a.state_identities(dict(states=[dict(row,reset_seed=8)]))


class StrataTests(unittest.TestCase):
    def test_time_and_age_are_crossed_andorders_balanced_without_doublecounting_heads(self):
        roots=[f'fixture-{i:03}' for i in range(64)];rows=s.assign(roots)
        self.assertEqual(rows,s.assign(list(reversed(roots))));self.assertEqual(len({r['root_id'] for r in rows}),64)
        for epoch in s.EPOCHS:
            for age in s.AGES:
                group=[r for r in rows if r['nominal_time_epoch']==epoch and r['old_age']==age]
                self.assertEqual(len(group),8)
                self.assertEqual(sum(r['head_order'][0]==6101 for r in group),4)
                for arm in s.ARMS:
                    for position in range(4):self.assertEqual(sum(r['branch_order'][position]==arm for r in group),2)
                self.assertTrue(all(r['cut_control']-r['parent_last_query_control']==age for r in group))
                self.assertTrue(all(r['primary_eligible']==(age<=3) for r in group))
        self.assertIsNone(s.rules()['new_root_count']);self.assertFalse(s.rules()['execution_enabled'])
    def test_duplicate_or_partial_blocks_are_not_silently_completed(self):
        for value in ([],['same']*32,[str(i) for i in range(31)]):
            with self.assertRaises(ValueError):s.assign(value)

    def test_budget_charges_cut_once_and_never_queries_at_terminal_horizon(self):
        budget = importlib.import_module('full_prefix_budget')
        design = s.assign([f'budget-fixture-{i}' for i in range(32)])
        for include_held_action in (False, True):
            expected = Counter()
            for root in design:
                cut = root['cut_control']
                for _ in root['head_order']:
                    expected['capture_controls'] += cut
                    expected['resets'] += 1
                    expected['active_queries'] += 2 + root['parent_last_query_control'] // 6
                    for arm in root['branch_order']:
                        if arm == 'NOOP_OR_PREVIOUS_ACTION' and not include_held_action:
                            continue
                        expected['branch_controls'] += 1000 - cut
                        expected['restores'] += 1
                        expected['active_queries'] += sum(
                            (control - cut) % 6 == 0 for control in range(cut + 1, 1000)
                        )
            result = budget.operation_ceiling(1, include_held_action=include_held_action)
            self.assertEqual(result['maximum_primary_roots'], 24)
            self.assertEqual({key: result['charges'][key] for key in expected}, dict(expected))
            self.assertEqual(result['charges']['physics_steps'], result['charges']['controls'] * 50)
            self.assertFalse(result['runtime_measured'])
            self.assertFalse(result['execution_enabled'])
    def test_unknown_is_bounded_andheads_are_never_two_roots(self):
        rows={str(head):dict(COMPLETE_NEW_PREFIX=1,COMPLETE_OLD_TAIL=0) for head in (6101,6102)}
        self.assertEqual(s.root_success_bounds(rows),dict(lower=1.,upper=1.,point=1.,independent_root_count=1))
        rows['6101']['COMPLETE_NEW_PREFIX']=None
        self.assertEqual(s.root_success_bounds(rows),dict(lower=.5,upper=1.,point=None,independent_root_count=1))
        rows['6102']['COMPLETE_OLD_TAIL']=None
        self.assertEqual(s.root_success_bounds(rows),dict(lower=0.,upper=1.,point=None,independent_root_count=1))
        with self.assertRaises(ValueError):s.root_success_bounds({'6101':rows['6101']})


class ArchiveProfileTests(unittest.TestCase):
    def test_exact_complete_metadata_capsule_andrequired_sources(self):
        worker=importlib.import_module('ancestry_ci_transfer')
        base=worker.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')
        members=[dict(name=n,bytes=1,sha256='b'*64) for n in sorted(worker.profile().REQUIRED|worker.profile().OPTIONAL)]
        archive=dict(name='doastra_'+worker.RUN_ID+'_'+('a'*16)+'.tar.gz',bytes=100,sha256='a'*64,files=members)
        value=dict(run_id=worker.RUN_ID,source_url='https://www.kaggle.com/example',
            upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=synthetic',
            drive_access_token='synthetic-token-only-for-tests',drive_expiry_epoch=time.time()+3600,
            folder_id='synthetic_folder_123',drive_file_id='synthetic_object_123',archive=archive,
            prep=dict(ref=worker.REF,kernel_id=123,version=1,provider_status='COMPLETE',source_sha256='c'*64,
                run_id=worker.RUN_ID,automatic_replay=False,compact_names=['COMPUTE.json'],
                archive={k:archive[k] for k in ('name','bytes','sha256')}),
            compact_results=[r for r in members if r['name']=='COMPUTE.json'])
        self.assertEqual(worker.parse_spec(json.dumps(value),base)['archive']['files'],members)
        value['archive']['files']=[r for r in members if r['name']!='IDENTITY_INPUTS.xz']
        with self.assertRaises(base.TransferError):worker.parse_spec(json.dumps(value),base)


if __name__=='__main__':unittest.main()
