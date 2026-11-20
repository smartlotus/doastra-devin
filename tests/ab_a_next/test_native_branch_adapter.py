"""Injected synthetic helpers only. No real model, native import or simulator."""
from dataclasses import dataclass
import importlib
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np


SOURCE=Path(__file__).resolve().parents[2]/'research/ab_a_next'
sys.path.insert(0,str(SOURCE))
a=importlib.import_module('native_branch_adapter')
p=a.protocol


@dataclass
class Plan:
    plan_id:str
    queried_at:int
    available_at:int
    actions:tuple
    source_id:str
    def lane_at(self,control):return control-self.queried_at
    def action_at(self,control):return self.actions[self.lane_at(control)]


class Budget:
    def __init__(self):self.counts=dict(restores=0,active_queries=0,controls=0);self.guards=0
    def guard(self):self.guards+=1


class FakeNative:
    PlanSpec=Plan
    def __init__(self):self.executed=[];self.queries=[];self.journals=[];self.success_control=None;self.error_control=None
    def Journal(self,path):
        entries=[];self.journals.append(entries)
        return NS(write=entries.append,close=lambda:None)
    def restore_cut_state(self,spec,budget,env,mj,codec,saved_cut,label):
        budget.counts['restores']+=1
        return NS(current=NS(control=saved_cut[0].slot.control),previous=NS(control=saved_cut[0].slot.control-1)),np.random.default_rng(1961)
    def query(self,policy,current,source,rng,budget,label,prepare,journal):
        t=current.current.control;self.queries.append(t);budget.counts['active_queries']+=1
        rng.integers(0,2**63-1)
        plan=Plan(label+':'+str(t),t,t,tuple([(.3,0.)]*6),source)
        journal.write(dict(kind='query',control=t));return plan
    def step(self,env,mj,codec,current,plan,phase,budget,label,success,journal):
        t=current.current.control
        if t==self.error_control:raise RuntimeError('synthetic step failure')
        action=plan.action_at(t)
        if not(.075<=action[0]<=.39 and -.17<=action[1]<=.17):
            journal.write(dict(kind='invalid_action',control=t));return current,action,'SELECTED_ACTION_OUTSIDE_ENVELOPE'
        self.executed.append((t,action));budget.counts['controls']+=1
        next_window=NS(current=NS(control=t+1),previous=current.current)
        terminal='ORIGINAL_NATIVE_FULL_SUCCESS' if t+1==self.success_control else ('NATIVE_HORIZON' if t+1==1000 else None)
        journal.write(dict(kind='control',control=t,action=action));return next_window,action,terminal


def fixture(cut_control=7,age=1,new_actions=None):
    old=dict(plan_id='old:'+str(cut_control-age),source_id='fte6101',queried_at=cut_control-age,
             available_at=cut_control-age,actions=tuple((.1+i*.01,0.) for i in range(6)))
    new=dict(plan_id='new:shared:'+str(cut_control),source_id='fte6101',queried_at=cut_control,available_at=cut_control,
             actions=tuple((.2+i*.01,0.) for i in range(6)) if new_actions is None else new_actions)
    queue=dict(old=old,new=new);rng={'ambient':'synthetic-original','policy':'synthetic-post-query'}
    cut=NS(slot=NS(cut_id='synthetic-cut',control=cut_control,source_id='fte6101'),
           rng_sha256=p.identity(rng),queue_sha256=p.identity(queue))
    saved=(cut,dict(queue=queue,rng=rng,features=[.15,0.]),Path('not-a-real-cut.npz'))
    native=FakeNative();checkpoints=[]
    ctx=a.Context(None,None,None,None,None,None,lambda run_id:False,
        lambda **kw:checkpoints.append(kw) or {'synthetic_only':True},lambda:{'ambient':'fake'},native,
        ('previous_action.x_m','previous_action.y_m'))
    return dict(run_id='synthetic-a2',binding='b'*64),Budget(),saved,ctx,native,checkpoints


class NativeAdapterTests(unittest.TestCase):
    def run_one(self,args,arm=p.COMPLETE_NEW_PREFIX):
        spec,budget,saved,ctx,native,checkpoints=args
        with tempfile.TemporaryDirectory() as directory:
            result=a.run_branch(spec,directory,budget,saved,arm,ctx)
        return result

    def test_six_new_prefix_and_common_absolute_continuation_clock(self):
        for arm in [p.COMPLETE_OLD_TAIL,p.COMPLETE_NEW_PREFIX,p.NEW_FIRST_ACTION_ONLY]:
            args=fixture();args[4].success_control=22
            r=self.run_one(args,arm)
            self.assertEqual(r['status'],'SUCCESS');self.assertEqual(args[4].queries,[13,19])
            first=args[4].executed[:6]
            old,new=args[2][1]['queue']['old'],args[2][1]['queue']['new']
            expected=(new['actions'] if arm==p.COMPLETE_NEW_PREFIX else
                (old['actions'][1:]+new['actions'][5:] if arm==p.COMPLETE_OLD_TAIL else
                 (new['actions'][0],)+old['actions'][2:]+new['actions'][5:]))
            self.assertEqual([x[1] for x in first],list(expected))
            self.assertEqual(r['committed_controls'],15)
            self.assertEqual(sum(x['kind']=='a2_selected_source' for x in args[4].journals[0]),15)

    def test_old_expiry_fill_m1_matches_first_new_sequence(self):
        for arm in [p.COMPLETE_OLD_TAIL,p.NEW_FIRST_ACTION_ONLY]:
            args=fixture(age=5);args[4].success_control=13
            self.assertEqual(self.run_one(args,arm)['status'],'SUCCESS')
            new=args[2][1]['queue']['new']['actions'];old=args[2][1]['queue']['old']['actions']
            expected=((old[5],)+new[1:]) if arm==p.COMPLETE_OLD_TAIL else new
            self.assertEqual([x[1] for x in args[4].executed],list(expected));self.assertEqual(args[4].queries,[])

    def test_early_success_and_horizon_do_not_execute_extra_controls(self):
        args=fixture();args[4].success_control=9
        self.assertEqual(self.run_one(args)['committed_controls'],2);self.assertEqual(args[4].queries,[])
        args=fixture(cut_control=997,age=1)
        r=self.run_one(args);self.assertEqual((r['status'],r['committed_controls']),('TIMEOUT',3))
        self.assertEqual([x[0] for x in args[4].executed],[997,998,999])

    def test_future_selected_refusal_no_whole_plan_exclusion(self):
        args=fixture(new_actions=tuple([(.2,0.)]*3+[(.8,0.)]+[(.2,0.)]*2))
        r=self.run_one(args);self.assertEqual((r['status'],r['committed_controls']),('ENVELOPE_REFUSAL',3))
        self.assertEqual([x[0] for x in args[4].executed],[7,8,9]);self.assertEqual(r['next_absolute_control'],10)

    def test_scoped_stop_full_checkpoint_payload_after_query(self):
        args=fixture();spec,budget,saved,ctx,native,checkpoints=args
        scopes=[]
        ctx.stop_requested=lambda run:scopes.append(run) or bool(native.queries)
        r=self.run_one(args);self.assertEqual(r['status'],'PAUSED');self.assertEqual(native.queries,[13])
        self.assertEqual([x[0] for x in native.executed],list(range(7,13)))
        self.assertTrue(all(x==spec['run_id'] for x in scopes))
        cp=checkpoints[0]
        for key in ['current','active_plan','policy_rng','ambient_rng_getter','budget_counts','committed_controls',
                    'schedule_digest','env','mj','codec','binding','cut_identity']:
            self.assertIn(key,cp)
        self.assertEqual((cp['next_absolute_control'],cp['next_query_control']),(13,19))
        self.assertEqual(cp['committed_controls'],6)

    def test_duplicate_start_explicitly_rejected(self):
        args=fixture();spec,budget,saved,ctx,native,_=args;native.success_control=8
        with tempfile.TemporaryDirectory() as directory:
            a.run_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx)
            counts=dict(budget.counts)
            with self.assertRaises(FileExistsError):a.run_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx)
            self.assertEqual(budget.counts,counts)

    def test_failure_has_partial_costs_and_no_retry(self):
        args=fixture();args[4].error_control=9
        r=self.run_one(args);self.assertEqual(r['status'],'TECHNICAL_UNKNOWN')
        self.assertEqual(r['branch_costs'],dict(restores=1,active_queries=0,controls=2))
        self.assertFalse(r['automatic_replay']);self.assertEqual(len(args[4].executed),2)

    def test_hold_is_rejected_without_explicit_native_admission(self):
        args=fixture();r=self.run_one(args,p.NOOP_OR_PREVIOUS_ACTION)
        self.assertEqual(r['status'],'TECHNICAL_UNKNOWN');self.assertEqual(args[4].executed,[])

    def test_stop_precedes_stop_aware_budget_guard(self):
        args=fixture();spec,budget,saved,ctx,native,checkpoints=args
        ctx.stop_requested=lambda run:budget.counts['controls']>=2
        original=budget.guard
        def guard():
            original()
            if budget.counts['controls']>=2:
                self.fail('STOP must reach the checkpoint before the STOP-aware native guard')
        budget.guard=guard
        result=self.run_one(args)
        self.assertEqual(result['status'],'PAUSED')
        self.assertEqual(len(checkpoints),1)
        self.assertEqual(checkpoints[0]['committed_controls'],2)

    def test_stop_arriving_at_native_guard_requires_no_uncertain_operation(self):
        class Boundary(RuntimeError):pass
        for uncertain in (False,True):
            args=fixture();spec,budget,saved,ctx,native,checkpoints=args
            native.Boundary=Boundary;stopped=[False];budget.value={'pending':None}
            ctx.stop_requested=lambda run:stopped[0]
            def guard():
                if budget.counts['controls']>=2:
                    stopped[0]=True
                    if uncertain:budget.value['pending']={'operation':'synthetic_uncommitted_query'}
                    raise Boundary('USER_STOP')
            budget.guard=guard
            result=self.run_one(args)
            self.assertEqual(result['status'],'TECHNICAL_UNKNOWN' if uncertain else 'PAUSED')
            self.assertEqual(len(checkpoints),0 if uncertain else 1)
            self.assertEqual(result['committed_controls'],2)

    def prepare_pause(self,directory,*,postquery=False,refusal=False):
        actions=tuple([(.2,0.)]*4+[(.8,0.)]+[(.2,0.)]) if refusal else None
        args=fixture(new_actions=actions);spec,budget,saved,ctx,native,_=args
        native.success_control=22
        states={};receipts=[]
        def checkpoint(**kw):
            # Full ResumeState injection exercises the adapter boundary; the
            # independent checkpoint suite covers real fakecodec byte roundtrip.
            proof=dict(run_id=kw['run_id'],binding=kw['binding'],schedule_digest=kw['schedule_digest'])
            body=json.dumps(proof).encode();path=Path(directory)/f'checkpoint-{len(receipts)}.json';path.write_bytes(body)
            sha=hashlib.sha256(body).hexdigest()
            receipt=dict(path=str(path),bytes=len(body),sha256=sha)
            state=NS(current=kw['current'],active_plan=kw['active_plan'],policy_rng=copy.deepcopy(kw['policy_rng']),
                committed_controls=kw['committed_controls'],next_absolute_control=kw['next_absolute_control'],
                next_query_control=kw['next_query_control'],schedule_digest=kw['schedule_digest'])
            states[sha]=(state,dict(kw['budget_counts']));receipts.append(receipt)
            return receipt
        ctx.checkpoint=checkpoint
        ctx.stop_requested=lambda run: bool(native.queries) if postquery else budget.counts['controls']>=2
        result=a.run_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx)
        self.assertEqual(result['status'],'PAUSED')
        ctx.stop_requested=lambda run:False
        def restore(receipt,**kw):
            state,counts=states[receipt['sha256']]
            self.assertIs(kw['expected_cut_identity'],saved[0])
            self.assertEqual(kw['expected_schedule_digest'],state.schedule_digest)
            self.assertEqual(kw['source_saved_cut'],saved[2])
            for key in ['controls','active_queries']:
                if budget.counts[key]!=counts[key]:raise ValueError('Cumulative budget rollback prohibited')
            budget.counts['restores']+=1
            return state
        return args,receipts,restore

    def test_resume_midblock_matches_continuous_actions_queries_and_total_commits(self):
        baseline=fixture();baseline[4].success_control=22;self.run_one(baseline)
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory)
            spec,budget,saved,ctx,native,_=args
            with patch('native_checkpoint.restore',side_effect=restore) as store:
                result=a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
            store.assert_called_once()
            self.assertEqual(result['status'],'SUCCESS')
            self.assertEqual(result['committed_controls'],15)
            self.assertEqual(native.executed,baseline[4].executed)
            self.assertEqual(native.queries,baseline[4].queries)
            self.assertEqual(budget.counts['controls'],baseline[1].counts['controls'])
            self.assertEqual(budget.counts['active_queries'],baseline[1].counts['active_queries'])
            self.assertEqual(budget.counts['restores'],baseline[1].counts['restores']+1)
            self.assertEqual(len(native.journals),2)

    def test_post_query_pause_resume_never_repeats_paid_query(self):
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory,postquery=True)
            spec,budget,saved,ctx,native,_=args
            self.assertEqual(native.queries,[13])
            with patch('native_checkpoint.restore',side_effect=restore):
                result=a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
            self.assertEqual(result['status'],'SUCCESS');self.assertEqual(native.queries,[13,19])
            self.assertEqual([x[0] for x in native.executed],list(range(7,22)))

    def test_resume_refusal_and_same_checkpoint_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory,refusal=True)
            spec,budget,saved,ctx,native,_=args
            with patch('native_checkpoint.restore',side_effect=restore) as store:
                result=a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
                self.assertEqual((result['status'],result['committed_controls']),('ENVELOPE_REFUSAL',4))
                with self.assertRaises(FileExistsError):a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
                self.assertEqual(store.call_count,1)
            self.assertEqual([x[0] for x in native.executed],list(range(7,11)))

    def test_wrong_arm_other_checkpoint_and_uncertain_pending_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory)
            spec,budget,saved,ctx,native,_=args
            with patch('native_checkpoint.restore',side_effect=restore) as store:
                with self.assertRaises((ValueError,FileNotFoundError)):
                    a.resume_branch(spec,directory,budget,saved,p.COMPLETE_OLD_TAIL,ctx,receipts[0])
                wrong=dict(receipts[0],sha256='f'*64)
                with self.assertRaises(ValueError):a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,wrong)
                budget.value={'pending':{'unknown':'reserved'}}
                with self.assertRaises(ValueError):a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
                store.assert_not_called()

    def test_resumed_stop_checkpoint_has_total_commits_and_new_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory)
            spec,budget,saved,ctx,native,_=args
            ctx.stop_requested=lambda run:budget.counts['controls']>=4
            with patch('native_checkpoint.restore',side_effect=restore):
                result=a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
            self.assertEqual(result['status'],'PAUSED')
            self.assertEqual(result['committed_controls'],4)
            self.assertEqual(result['next_absolute_control'],11)
            self.assertEqual(len(receipts),2)

    def test_original_queue_or_policy_rng_metadata_change_refused_before_restore(self):
        for key in ['queue','rng']:
            with tempfile.TemporaryDirectory() as directory:
                args,receipts,restore=self.prepare_pause(directory)
                spec,budget,saved,ctx,native,_=args
                if key=='queue':saved[1]['queue']['new']['plan_id']='changed:shared:7'
                else:saved[1]['rng']['policy']='changed-post-query'
                with patch('native_checkpoint.restore',side_effect=restore) as store:
                    with self.assertRaises(ValueError):a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
                    store.assert_not_called()

    def test_restore_rejects_old_checkpoint_after_later_committed_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            args,receipts,restore=self.prepare_pause(directory)
            spec,budget,saved,ctx,native,_=args
            budget.counts['controls']+=1
            before_actions=list(native.executed);before_queries=list(native.queries)
            with patch('native_checkpoint.restore',side_effect=restore):
                result=a.resume_branch(spec,directory,budget,saved,p.COMPLETE_NEW_PREFIX,ctx,receipts[0])
            self.assertEqual(result['status'],'TECHNICAL_UNKNOWN')
            self.assertEqual(native.executed,before_actions);self.assertEqual(native.queries,before_queries)
            self.assertFalse(result['automatic_replay'])

    def test_qualification_prefix12_keeps_fresh6_and_one_continuation_query(self):
        args=fixture();args[0].update(mode='A2_NATIVE_QUALIFICATION',qualification_controls_per_branch=12,qualification_end_control=19)
        result=self.run_one(args)
        self.assertEqual((result['status'],result['committed_controls']),('QUALIFICATION_PREFIX_COMPLETE',12))
        self.assertEqual(args[4].queries,[13])
        self.assertEqual([x[1] for x in args[4].executed[:6]],list(args[2][1]['queue']['new']['actions']))
        self.assertEqual([x[0] for x in args[4].executed],list(range(7,19)))

    def test_formal_truncation_and_invalid_qualification_prefix_rejected(self):
        for changes in [dict(qualification_controls_per_branch=12,qualification_end_control=19),
                dict(mode='FORMAL',qualification_controls_per_branch=12),
                dict(mode='A2_NATIVE_QUALIFICATION',qualification_controls_per_branch=1,qualification_end_control=8),
                dict(mode='A2_NATIVE_QUALIFICATION',qualification_controls_per_branch=12,qualification_end_control=20)]:
            args=fixture();args[0].update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.run_one(args)
            self.assertEqual(args[4].executed,[])


if __name__=='__main__':unittest.main()
