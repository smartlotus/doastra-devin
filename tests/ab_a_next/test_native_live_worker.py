"""File-only control tests: no torch, native environment or provider work."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/ab_a_next'))
w=importlib.import_module('native_live_worker')


class Clock:
    def __init__(self):self.now=10.;self.on_sleep=lambda:None
    def __call__(self):return self.now
    def sleep(self,seconds):self.now+=seconds;self.on_sleep()


class LiveWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.ops/local');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.case=self.root/'case';self.case.mkdir()
        self.control=self.case/'live_control';self.control.mkdir()
        self.process=self.root/'process';self.process.mkdir()
        self.budget_dir=self.root/'budget';self.budget_dir.mkdir()
        self.global_dir=self.root/'global';self.global_dir.mkdir()
        self.payload=dict(stage='start',case_directory=str(self.case),budget_directory=str(self.budget_dir),
            counts_before=dict(active_queries=0),unit=dict(mode='LIVE_POST_QUERY',arm='COMPLETE_NEW_PREFIX',
            cut=dict(root_id='a04-train-01',head=6101,cut_id='a04-train-01-t007',control=7,source_id='fte6101')),
            spec=dict(run_id='native-live-test',binding='b'*64,mode='A2_NATIVE_QUALIFICATION',
                limits=dict(w.LIMITS),qualification_controls_per_branch=12,qualification_end_control=19,
                deadline_monotonic=100.,stop_root=str(self.global_dir),
                live_control=dict(profile=w.PROFILE,trial='a'*32,wait_seconds=2.)))
        self.clock=Clock();self.controller=self.make()
        self.budget=NS(counts=dict(controls=6,active_queries=1),value=dict(pending=None))

    def make(self):
        return w.LiveController(self.payload,self.process,clock=self.clock,sleep=self.clock.sleep)

    def put(self,name,value):w.publish(self.control/name,value)

    def arm_stop(self):
        self.controller.preflight()
        self.clock.on_sleep=lambda:self.put('STOP.json',self.controller.value('STOP'))
        before=copy.deepcopy(self.budget.__dict__)
        self.assertTrue(self.controller.stopped('native-live-test',control=13,budget=self.budget))
        self.assertEqual(self.budget.__dict__,before)
        self.assertEqual(w.read(self.control/'READY.json'),self.controller.ready())

    def resume_payload(self):
        self.arm_stop()
        checkpoint=self.case/'checkpoint';checkpoint.mkdir()
        path=checkpoint/'COMPLETE.json'
        w.publish(path,dict(run_id=self.payload['spec']['run_id'],binding='b'*64,committed_controls=6,
            next_absolute_control=13,next_query_control=19,active_plan=dict(queried_at=13),
            budget_counts=dict(active_queries=1)))
        self.payload.update(stage='resume',receipt=dict(path=str(path),bytes=path.stat().st_size,sha256=w.sha(path)))
        command=self.controller.value('RESUME',checkpoint_sha256=w.sha(path),stop_sha256=w.sha(self.control/'STOP.json'))
        self.put('RESUME.json',command)
        return command

    def test_waits_for_actual_request_then_resumes_without_consuming_stop_or_charging(self):
        command=self.resume_payload();stop=(self.control/'STOP.json').read_bytes()
        self.controller=self.make();self.controller.preflight()
        self.assertEqual(w.read(self.process/'EXPLICIT_LIVE_RESUME.json')['command'],command)
        before=copy.deepcopy(self.budget.__dict__)
        for control in range(13,19):
            self.assertFalse(self.controller.stopped('native-live-test',control=control,budget=self.budget))
        self.assertEqual(self.budget.__dict__,before)
        self.assertEqual((self.control/'STOP.json').read_bytes(),stop)
        self.assertFalse((self.case/'QUALIFICATION_STOP.json').exists())
        with self.assertRaises(FileExistsError):self.make().preflight()

    def test_pre_query_check_does_not_arm(self):
        self.controller.preflight();self.budget.counts['active_queries']=0
        self.assertFalse(self.controller.stopped('native-live-test',control=13,budget=self.budget))
        self.assertFalse((self.control/'READY.json').exists())

    def test_missing_request_times_out_without_injected_stop(self):
        self.controller.preflight()
        with self.assertRaises(TimeoutError):self.controller.stopped('native-live-test',control=13,budget=self.budget)
        self.assertFalse((self.control/'STOP.json').exists())
        self.assertEqual(self.budget.counts,dict(controls=6,active_queries=1))
        self.assertLessEqual(self.clock.now,12.000001)

    def test_wrong_run_trial_and_malformed_stop_fail_closed(self):
        for change in ({'run_id':'other'},{'trial':'c'*32},{'binding':'c'*64},{'extra':True}):
            with self.subTest(change=change):
                for path in self.control.iterdir():path.unlink()
                c=self.make();self.clock.on_sleep=lambda change=change:self.put('STOP.json',dict(c.value('STOP'),**change))
                with self.assertRaises(ValueError):c.stopped('native-live-test',control=13,budget=self.budget)
        for path in self.control.iterdir():path.unlink()
        c=self.make();self.clock.on_sleep=lambda:(self.control/'STOP.json').write_text('{bad')
        with self.assertRaises(json.JSONDecodeError):c.stopped('native-live-test',control=13,budget=self.budget)

    def test_resume_rejects_wrong_checkpoint_or_changed_stop(self):
        for field in ('checkpoint_sha256','stop_sha256','trial'):
            with self.subTest(field=field):
                for path in self.control.iterdir():path.unlink()
                if (self.case/'checkpoint').exists():
                    for path in (self.case/'checkpoint').iterdir():path.unlink()
                    (self.case/'checkpoint').rmdir()
                self.payload['stage']='start';self.controller=self.make();self.clock.now=10.
                command=self.resume_payload();command[field]='d'*64
                (self.control/'RESUME.json').write_text(json.dumps(command))
                with self.assertRaises(ValueError):self.make().preflight()

    def test_tampered_checkpoint_and_missing_resume_fail_before_native_import(self):
        self.resume_payload()
        (self.control/'RESUME.json').unlink()
        with self.assertRaises(ValueError):self.make().preflight()
        Path(self.payload['receipt']['path']).write_text('{}')
        with self.assertRaises(ValueError):self.make().preflight()

    def test_global_stop_is_never_consumed_by_resume(self):
        self.resume_payload();(self.global_dir/'STOP').write_text('')
        with self.assertRaisesRegex(ValueError,'User STOP'):self.make().preflight()
        self.assertTrue((self.global_dir/'STOP').exists())

    def test_scoped_foreign_user_stop_ignored_matching_and_global_stop_honored(self):
        w.publish(self.budget_dir/'STOP.json',dict(run_id='other'))
        self.controller.preflight()
        (self.budget_dir/'STOP.json').write_text(json.dumps(dict(run_id='native-live-test')))
        self.assertTrue(self.controller.stopped('native-live-test',control=8,budget=self.budget))
        self.assertFalse((self.control/'READY.json').exists())

    def test_user_stop_during_wait_returns_for_existing_checkpoint_callback(self):
        self.clock.on_sleep=lambda:(self.global_dir/'STOP').write_text('')
        self.assertTrue(self.controller.stopped('native-live-test',control=13,budget=self.budget))
        self.assertFalse((self.control/'STOP.json').exists())

    def test_uncommitted_budget_and_excess_query_cannot_arm(self):
        self.budget.value['pending']={'operation':'query'}
        with self.assertRaises(ValueError):self.controller.stopped('native-live-test',control=13,budget=self.budget)
        self.budget.value['pending']=None;self.budget.counts['active_queries']=2
        with self.assertRaises(ValueError):self.controller.stopped('native-live-test',control=13,budget=self.budget)
        self.assertFalse((self.control/'READY.json').exists())

    def test_profile_caps_and_deadline_fail_closed(self):
        self.payload['spec']['limits']['controls']=24
        with self.assertRaises(ValueError):self.make()
        self.payload['spec']['limits']=dict(w.LIMITS)
        self.payload['spec']['live_control']['wait_seconds']=float('inf')
        with self.assertRaises(ValueError):self.make()
        self.payload['spec']['live_control']['wait_seconds']=1
        self.payload['spec']['deadline_monotonic']=9.
        with self.assertRaisesRegex(ValueError,'deadline'):self.make().preflight()


if __name__=='__main__':unittest.main()
