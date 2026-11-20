"""Fixed qualification orchestration with caller-supplied synthetic workers."""
import copy
import importlib
import json
from pathlib import Path
import sys
import types
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
q=importlib.import_module('native_qualification')


def records(cut=7):
    output=[]
    for i in range(12):
        if i==6:output.append(dict(kind='query',plan=dict(plan_id='continuation:13',source_id='fte6101',queried_at=cut+6,available_at=cut+6,actions=[[.2,0.]]*6),
            nonce=123,feature_sha256='d'*64,raw_model_input_sha256='e'*64,observation_sha256='f'*64))
        output.append(dict(kind='control',control=cut+i,action=[.2+i*.001,0.],observation_sha256='a'*64,integration_sha256='b'*64,
            terminated=False,truncated=False,truth_before={'control':cut+i},truth_after={'control':cut+i+1}))
    output.append(dict(kind='terminal',status='QUALIFICATION_PREFIX_COMPLETE',pending_budget_operation=None,policy_rng_sha256='1'*64,ambient_rng_sha256='2'*64))
    return output


def fixture():
    proposal=json.loads((TASK/'plans/20261112_ab_a_next/A2_NATIVE_QUALIFICATION_PROPOSAL_001.json').read_bytes())
    budget=types.SimpleNamespace(value={'pending':None},counts=dict(controls=0,active_queries=0,restores=0,physics_steps=0,branch_controls=0,resets=0,optimizer_updates=0))
    calls=[]
    def worker(unit,*,stage,budget,receipt):
        calls.append((unit['order'],stage));mode=unit['mode'];full=records()
        if mode=='CONTINUOUS':selected=full;controls=12;queries=1
        elif stage=='start':
            n=3 if mode=='STOP_AFTER_3' else 7
            selected=full[:n]+[dict(kind='terminal',status='PAUSED',pending_budget_operation=None,policy_rng_sha256='3'*64,ambient_rng_sha256='2'*64)]
            controls=3 if mode=='STOP_AFTER_3' else 6;queries=int(mode=='STOP_POST_QUERY')
        else:
            n=3 if mode=='STOP_AFTER_3' else 7
            selected=full[n:];controls=9 if mode=='STOP_AFTER_3' else 6;queries=int(mode=='STOP_AFTER_3')
        budget.counts['controls']+=controls;budget.counts['branch_controls']+=controls;budget.counts['physics_steps']+=50*controls
        budget.counts['active_queries']+=queries;budget.counts['restores']+=1
        return dict(identity=dict(pid=len(calls),creation_time=100.+len(calls),evidence='segment'+str(len(calls)),source_sha256='c'*64),
            records=copy.deepcopy(selected),terminal=copy.deepcopy(selected[-1]),budget_counts=dict(budget.counts),checkpoint_receipt={'synthetic':'receipt'})
    return proposal,budget,worker,calls


class QualificationTests(unittest.TestCase):
    def test_fixed24_units_and40_workers_respect_all_cumulative_caps(self):
        proposal,budget,worker,calls=fixture();r=q.run(proposal,budget=budget,worker_run=worker,source_sha256='c'*64)
        self.assertEqual(r['status'],'ENGINEERING_PREFIX_REPLAY_COMPARISON_PASS');self.assertEqual(len(calls),40)
        self.assertEqual({k:budget.counts[k] for k in q.CAPS},q.CAPS)
        self.assertFalse(r['native_qualified']);self.assertFalse(r['actual_cloud_driver_complete'])
        self.assertEqual([u['order'] for u in r['units']],list(range(24)))

    def test_first_failure_preserves_remaining_units_without_retry(self):
        proposal,budget,worker,calls=fixture()
        def bad(unit,**kwargs):
            value=worker(unit,**kwargs)
            if unit['order']==1:value['terminal']['status']='SUCCESS'
            return value
        r=q.run(proposal,budget=budget,worker_run=bad,source_sha256='c'*64)
        self.assertEqual(r['failed_order'],1);self.assertEqual(len(calls),2)
        self.assertTrue(all(u['status']=='NOT_RUN' for u in r['units'][2:]));self.assertEqual(budget.counts['controls'],15)
        self.assertEqual(r['units'][1]['attempts'][0]['terminal']['status'],'SUCCESS')

    def test_same_worker_or_changed_physical_stream_rejected(self):
        for mutation in ('worker','observation','query','order','nonce','raw_input','final_rng'):
            left=records();right=copy.deepcopy(left)
            a=dict(pid=1,creation_time=1.,evidence='start',source_sha256='c'*64)
            b=dict(pid=2,creation_time=2.,evidence='resume',source_sha256='c'*64)
            if mutation=='worker':b.update(pid=1,creation_time=1.)
            elif mutation=='observation':right[3]['observation_sha256']='d'*64
            elif mutation=='query':right.insert(7,copy.deepcopy(right[6]))
            elif mutation=='nonce':right[6]['nonce']+=1
            elif mutation=='raw_input':right[6]['raw_model_input_sha256']='0'*64
            elif mutation=='final_rng':right[-1]['policy_rng_sha256']='0'*64
            else:right[2],right[3]=right[3],right[2]
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):q.compare(left,right,cut=7,start_identity=a,resume_identity=b,source_sha256='c'*64)

    def test_undercharged_work_is_not_accepted(self):
        proposal,budget,worker,calls=fixture()
        def bad(unit,**kwargs):
            value=worker(unit,**kwargs);budget.counts['controls']-=1;value['budget_counts']=dict(budget.counts);return value
        r=q.run(proposal,budget=budget,worker_run=bad,source_sha256='c'*64)
        self.assertEqual(r['failed_order'],0);self.assertEqual(len(calls),1)

    def test_changed_order_or_smaller_budget_refuses_before_any_worker(self):
        for field in ('order','max_native_controls','max_continuation_policy_queries','max_native_restores'):
            proposal,budget,worker,calls=fixture()
            if field=='order':proposal['historical_cut_inputs'].reverse()
            else:proposal[field]-=1
            with self.subTest(field=field),self.assertRaises(ValueError):q.run(proposal,budget=budget,worker_run=worker,source_sha256='c'*64)
            self.assertEqual(calls,[])


if __name__=='__main__':unittest.main()
