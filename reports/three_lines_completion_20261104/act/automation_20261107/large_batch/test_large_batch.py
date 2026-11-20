"""Offline checks only: no provider, process, formal fixture, or live-state mutation."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'runtime')]
from session_policy import policy_for_revision, policy_for_admission, policy_for_history_admission
import common
import batch

# Staging directory is automation_20261107/large_batch; ACT is two levels above.
BASE = HERE.parent.parent / 'continuation006/prepared001/delta_input/PAYLOAD.json'

class PolicyTests(unittest.TestCase):
    def payload(self, revision=45, n=4):
        value = json.loads(BASE.read_bytes())
        value['runtime_sources'] = {}
        if revision >= 46:
            value['formal_admission'].update(status='ROOT_FROZEN_NATIVE_BATCH046',
                engineering_revision=revision, provider_seconds=7200, episodes=n)
        else:
            value['formal_admission']['episodes'] = n
        return value

    def check_admission(self, value):
        frontier = types.SimpleNamespace(checked=lambda *args: None)
        native = types.SimpleNamespace(STATUS=value['formal_admission']['persistence_status'])
        with patch.dict(sys.modules, frontier=frontier, native=native):
            return batch.validate_admission(value)

    def test_legacy_exact_and_limits(self):
        self.check_admission(self.payload())
        self.assertEqual(policy_for_revision(45)['provider_seconds'], 2400)
        for n in (0, 5, 16, True):
            with self.assertRaises(ValueError): self.check_admission(self.payload(n=n))

    def test_original_act029_admission_is_history_only(self):
        admission=self.payload()['formal_admission']
        admission['status']='ROOT_FROZEN_NATIVE_BATCH026'
        self.assertEqual(policy_for_history_admission(29,admission),policy_for_revision(29))
        with self.assertRaises(ValueError):policy_for_admission(admission)
        with self.assertRaises(ValueError):policy_for_history_admission(30,admission)

    def test_large_exact_and_bounds(self):
        for n in (1, 16): self.check_admission(self.payload(46, n))
        p = policy_for_revision(46)
        self.assertEqual((p['max_batch'],p['provider_seconds'],p['scope_wall_seconds']), (16,7200,7190))
        self.assertLess(16*400+180,p['work_deadline_seconds'])
        for n in (0,17,True):
            with self.assertRaises(ValueError): self.check_admission(self.payload(46,n))
        for key,value in [('engineering_revision',45),('provider_seconds',2400),
                          ('whole_case_wall_seconds',399),('whole_case_wall_seconds',401)]:
            payload=self.payload(46,16);payload['formal_admission'][key]=value
            with self.assertRaises(ValueError):self.check_admission(payload)

    def test_prefix_history_revision_limit(self):
        units = [f'unit{i}' for i in range(351)]
        def records(new_count):
            position=common.LEGACY_COUNT;result={}
            for rev in range(29,47):
                count=new_count if rev==46 else 4
                completed=units[position:position+count];position+=count
                result[rev]=dict(status=common.accepted_status(rev),remote_terminal_verified=True,
                    identity=dict(ref=common.reference(rev),version=1,provider_status='COMPLETE'),
                    contract_sha256=common.CONTRACT, original_unknown_no_replay=common.UNKNOWN,
                    completed_units=completed,native_commits=[dict(unit=u) for u in completed],
                    formal_partition_after=dict(accepted=common.INHERITED+position,unknown_no_replay=2,
                                                known_unexecuted=len(units)-position),
                    known_qualification_queries_after=52+4*(rev-28))
            return result
        with patch.object(common,'eligible',return_value=units), patch.object(common,'acceptance_path',side_effect=lambda r:r):
            with patch.object(common,'read',side_effect=lambda r:records(16)[r]):
                self.assertEqual(len(common.acceptance_chain(46)[-1][1]['completed_units']),16)
            with patch.object(common,'read',side_effect=lambda r:records(17)[r]):
                with self.assertRaises(AssertionError):common.acceptance_chain(46)
            bad=records(16);bad[45]['completed_units']+=['extra']
            with patch.object(common,'read',side_effect=lambda r:bad[r]):
                with self.assertRaises(AssertionError):common.acceptance_chain(45)

    def test_scope_retains_order_unknowns_qualification_and_caps(self):
        value=self.payload(46,16);value['started_wall']=1234
        units=[f'unit{i}' for i in range(351)]
        verified=dict.fromkeys(units[:87])
        prior=dict(controls=100,physics_steps=5000,neural_queries=20)
        plan=dict(inheritance={'id':'original'},closure={},source={'id':'original'})
        evidence=types.SimpleNamespace(value=dict(contract={},decision={},unknown=common.UNKNOWN,
            eligible=units,historical_costs={}))
        ledger=types.SimpleNamespace(read=lambda p:plan,digest=lambda x:'a'*64)
        source=types.SimpleNamespace(Evidence=lambda *args:evidence,ELIGIBLE=units)
        adapter=types.SimpleNamespace(validate_scope=lambda *args:None)
        frontier=types.SimpleNamespace(checked=lambda *args:None,
            load=lambda *args:(verified,prior,dict(qualification_queries_before_next_deployment=
                                                  value['formal_admission']['known_qualification_query_spend'])))
        modules={'research.pusht_formal_eval_20261024.ledger':ledger,
                 'research.act_continuation_20261027.recovery351.evidence':source,
                 'research.act_continuation_20261027.recovery351.adapter':adapter,
                 'frontier':frontier,
                 'native':types.SimpleNamespace(STATUS=value['formal_admission']['persistence_status'])}
        with patch.dict(sys.modules,modules),patch.object(Path,'read_text',return_value='boot-id'):
            scope,_,selected=batch.scope_and_units('unused',value)
        self.assertEqual(selected,units[87:103])
        self.assertEqual(scope['unknown'],common.UNKNOWN)
        self.assertEqual(scope['budget'],dict(wall_seconds=7190,controls=16100,
                                             physics_steps=805000,neural_queries=2692))
        self.assertEqual(scope['native_persistence_revision']['qualification_query_cap'],4)
        self.assertFalse(scope['old_run_reopened'])
        self.assertFalse(scope['confirmatory_statistics_allowed'])

    def test_exact_science_caps_and_all_sources_parse(self):
        for p in HERE.rglob('*.py'):ast.parse(p.read_text(encoding='utf8'),filename=str(p))
        source=(HERE/'runtime/batch.py').read_text()
        for fragment in ('len(selected)*1000','len(selected)*50000','len(selected)*167','qualification_query_cap=4'):
            self.assertIn(fragment,source)
        self.assertEqual(common.UNKNOWN,['2036103200/home/24_7101','2036103204/home/24_7101'])

if __name__=='__main__':unittest.main()
