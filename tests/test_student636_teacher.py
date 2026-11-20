"""CPU fixtures: query provenance and bounded replay; no native/model acceptance."""
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from research import student636_teacher as subject
from research.skill_recovery import common
from research.teacher_state_effect import branch
from test_teacher_state_effect import Backend


def frame(value=0):
    return dict(cam_top=np.full((3,4,3),value,dtype=np.uint8),
                cam_side=np.full((3,4,3),value+1,dtype=np.uint8),
                **{n:float(value) for n in common.STATE_NAMES})


class DDPMScheduler:
    timesteps=list(range(100))


class Teacher:
    def __init__(self,raw=None,after=None):
        self.calls=0;self.after=after
        self.raw=np.full((16,2),.2,dtype=np.float32) if raw is None else raw
        self.policy=SimpleNamespace(diffusion=SimpleNamespace(noise_scheduler=DDPMScheduler()))
    def chunk(self,window,seed):
        self.calls+=1
        if self.after:self.after()
        return self.raw.copy()


class MemoryLedger:
    def __init__(self,run):self.run=run;self.controls=0;self.queries=0
    def tick(self):pass
    def account(self):pass
    def reserve_control(self):self.controls+=1
    def reserve_query(self):self.queries+=1;return self.queries


class StudentTeacherTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(dir=subject.ROOT/'.runtime',prefix='test_student636_teacher_')
        self.run=Path(self.temp.name);self.cfg=dict(digest='fixture',teacher_weights_sha256='a'*64)
        self.clock=[0.];self.ledger=subject.Ledger(self.run,'fixture',clock=lambda:self.clock[0])
        self.window=[frame(0),frame(1)];self.native=np.arange(6,dtype=np.float64)
    def tearDown(self):self.temp.cleanup()
    def query(self,teacher,window=None,native=None,step=636):
        return subject.query(self.run,self.cfg,subject.CASES[0],step,
            self.window if window is None else window,self.native if native is None else native,
            self.ledger,lambda:teacher)
    def test_cache_replay_avoids_second_model_construction_or_query(self):
        t=Teacher();key,chunk,replayed=self.query(t)
        self.assertFalse(replayed);self.assertTrue(np.array_equal(chunk,t.raw[1:7]))
        with patch.object(subject,'seed_for',wraps=subject.seed_for):
            key2,chunk2,replayed=subject.query(self.run,self.cfg,subject.CASES[0],636,
                self.window,self.native,self.ledger,lambda:self.fail('cached path constructed teacher'))
        self.assertTrue(replayed);self.assertEqual(key,key2);self.assertEqual(t.calls,1)
        self.assertEqual(self.ledger.state['teacher_queries'],1)
        self.assertTrue(np.array_equal(chunk,chunk2))
    def test_cache_refuses_changed_rgb_full_state_or_seed(self):
        self.query(Teacher())
        changed=copy.deepcopy(self.window);changed[0]['cam_top'][0,0,0]=3
        for kwargs in (dict(window=changed),dict(native=self.native+1)):
            with self.assertRaisesRegex(ValueError,'identity differs'):self.query(Teacher(),**kwargs)
        self.cfg['teacher_weights_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'identity differs'):self.query(Teacher())
    def test_unknown_reserved_query_never_resampled(self):
        t=Teacher(raw=np.zeros((16,2),dtype=np.float64))
        with self.assertRaisesRegex(ValueError,'float32'):self.query(t)
        self.assertEqual(self.ledger.state['teacher_queries'],1)
        with self.assertRaisesRegex(ValueError,'uncommitted'):self.query(t)
        self.assertEqual(t.calls,1);self.assertEqual(self.ledger.state['teacher_queries'],1)
    def test_stop_during_sampling_commits_output_before_pause(self):
        t=Teacher(after=lambda:(self.run/'STOP').write_text('fixture'))
        with self.assertRaises(subject.qualified.PauseRequested):self.query(t)
        self.assertIsNotNone(common.episode_unit(self.run,'teacher_queries',subject.CASES[0]+'|636'))
        (self.run/'STOP').unlink()
        self.assertTrue(self.query(t)[2]);self.assertEqual(t.calls,1)
    def test_query_and_control_caps_reserve_before_work_and_persist(self):
        self.ledger.state['teacher_queries']=122
        t=Teacher()
        with self.assertRaises(subject.qualified.BudgetExceeded):self.query(t)
        self.assertEqual(t.calls,0)
        self.ledger.state['controls']=4048
        with self.assertRaises(subject.qualified.BudgetExceeded):self.ledger.reserve_control()
        self.ledger.account();resumed=subject.Ledger(self.run,'fixture',clock=lambda:self.clock[0])
        self.assertEqual(resumed.state['teacher_queries'],122);self.assertEqual(resumed.state['controls'],4048)
    def test_time_and_attempt_caps_not_reset_by_resume(self):
        self.ledger.begin_case(subject.CASES[0]);self.ledger.begin_case(subject.CASES[0])
        with self.assertRaises(subject.qualified.BudgetExceeded):self.ledger.begin_case(subject.CASES[0])
        self.clock[0]=901
        with self.assertRaises(subject.qualified.BudgetExceeded):self.ledger.tick()
        resumed=subject.Ledger(self.run,'fixture',clock=lambda:self.clock[0])
        with self.assertRaises(subject.qualified.BudgetExceeded):resumed.tick()
    def test_draft_authority_denied_before_resources_or_run_creation(self):
        c=dict(schema='student636-frozen-teacher-v1',caps=subject.CAPS,cases=list(subject.CASES),
            start=636,end=1000,raw_slice=[1,7],nfe=100,status='DRAFT_NOT_AUTHORIZED',launch_authorized=False,
            state_id=subject.qualified.STATE_ID,executed_length=6,scheduler='DDPMScheduler',
            new_training=0,new_reset_ids=0,automatic_downstream=False)
        c['digest']=subject.qualified.digest(c);path=self.run/'draft.json';common.write_json(path,c)
        target=self.run/'must_not_exist'
        with patch.object(subject,'qualified_inputs',side_effect=AssertionError('loaded resources')):
            with self.assertRaisesRegex(ValueError,'authorization required'):subject.execute(target,path)
        self.assertFalse(target.exists())
    def test_exact_run_binding_checked_before_owner_or_data(self):
        with patch.object(subject,'contract',return_value=dict(run='.runtime/another_fixture')):
            with self.assertRaisesRegex(ValueError,'different exact run'):subject.execute(self.run,self.run/'unused')
    def continuation(self,t):
        b=Backend();saved=branch.snapshot(b);ledger=MemoryLedger(self.run)
        row,a=subject.continue_case(b,self.cfg,subject.CASES[0],saved,self.window,ledger,lambda:t,lambda *args:None)
        case=dict(model=subject.CASES[0],endpoint_sha256='endpoint')
        row.update(contract_digest=self.cfg['digest'],student_endpoint_sha256='endpoint')
        subject.validate_continuation(self.run,self.cfg,case,row,a,saved['integration'])
        return b,saved,ledger,row,a,case
    def test_early_success_only_records_actual_lanes_and_restores636(self):
        raw=np.full((16,2),.2,dtype=np.float32);raw[3]=9
        b,saved,ledger,row,a,case=self.continuation(Teacher(raw))
        self.assertTrue(row['success']);self.assertEqual(row['continuation_controls'],3)
        self.assertEqual(row['first_success_absolute_step'],639);self.assertEqual(ledger.controls,3)
        self.assertEqual(row['query_executions'][0]['executed_lanes'],3)
        subject.restore(b,saved);self.assertEqual(b.env.current_step,636)
        self.assertTrue(np.array_equal(branch.integration(b),saved['integration']))
        self.assertTrue(np.array_equal(saved['data'].state,np.zeros(3)))
        row['query_executions'][0]['executed_lanes']=6
        with self.assertRaises(ValueError):subject.validate_continuation(self.run,self.cfg,case,row,a,saved['integration'])
    def test_horizon_last_query_executes_four_no_padded_failure_labels(self):
        # Fake observations need actual teacher input fields on each step.
        original=Backend.__init__
        def init(backend):
            original(backend);step=backend.env.step
            def enriched(action):
                obs,reward,done,truncated,info=step(action)
                obs.update(frame(2));return obs,reward,done,truncated,info
            backend.env.step=enriched
        with patch.object(Backend,'__init__',init):
            b,saved,ledger,row,a,case=self.continuation(Teacher(raw=np.zeros((16,2),dtype=np.float32)))
        self.assertFalse(row['success']);self.assertEqual(row['final_absolute_step'],1000)
        self.assertEqual(ledger.controls,364);self.assertEqual(len(row['query_executions']),61)
        self.assertEqual(row['query_executions'][-1]['executed_lanes'],4)
        self.assertEqual(a['action_xy'].shape,(364,2));self.assertEqual(a['integration'].shape,(365,6))
    def test_decision_preserves_two_correlated_cases_and_negative_scope(self):
        for successes in (0,1,2):
            rows=[dict(model=m,success=i<successes) for i,m in enumerate(subject.CASES)]
            result=subject.decide(rows);self.assertEqual(result['successes'],successes)
            self.assertFalse(result['independent_confirmation']);self.assertFalse(result['student_learning_established'])
        with self.assertRaisesRegex(ValueError,'both fixed'):subject.decide(rows[:1])


if __name__=='__main__':unittest.main()
