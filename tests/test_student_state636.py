"""CPU behavioral checks; none asserts native GPU qualification or reachability."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from research import student_state636 as q


class QualificationTests(unittest.TestCase):
    def setUp(self):
        (q.ROOT/'.runtime').mkdir(exist_ok=True)
        self.temp=TemporaryDirectory(dir=q.ROOT/'.runtime',prefix='student636_test_')
        self.run=Path(self.temp.name).resolve()
        self.assertTrue(self.run.is_relative_to(q.ROOT.resolve()))

    def tearDown(self):
        self.temp.cleanup()

    def test_paused_attempts_remain_charged_after_resume(self):
        clock=[0.]
        ledger=q.Ledger(self.run,'fixed',lambda:clock[0])
        ledger.begin_case('candidate_6101')
        for _ in range(6):ledger.reserve_control()
        (self.run/'STOP').write_text('test',encoding='utf-8')
        clock[0]=2.
        with self.assertRaises(q.PauseRequested):ledger.tick()
        (self.run/'STOP').unlink()
        resumed=q.Ledger(self.run,'fixed',lambda:clock[0])
        resumed.begin_case('candidate_6101')
        self.assertEqual(resumed.state['controls'],6)
        self.assertEqual(resumed.state['spent_seconds'],2.)
        self.assertEqual(resumed.state['resets'],2)
        with self.assertRaises(q.BudgetExceeded):resumed.begin_case('candidate_6101')
        self.assertEqual(resumed.state['resets'],2)

    def test_cap_and_contract_cannot_reset_cumulative_spending(self):
        ledger=q.Ledger(self.run,'fixed',lambda:0.)
        ledger.state['controls']=q.CAPS['controls'];ledger.account()
        with self.assertRaises(q.BudgetExceeded):ledger.reserve_control()
        with self.assertRaisesRegex(ValueError,'identity'):q.Ledger(self.run,'changed',lambda:0.)
        self.assertEqual(q.Ledger(self.run,'fixed',lambda:0.).state['controls'],q.CAPS['controls'])

    def test_time_cap_is_not_an_advisory_estimate(self):
        clock=[0.];ledger=q.Ledger(self.run,'fixed',lambda:clock[0]);clock[0]=901.
        with self.assertRaises(q.BudgetExceeded):ledger.reserve_control()
        self.assertEqual(ledger.state['controls'],0)

    def test_physical_checks_reject_broadcasting_nonfinite_and_real_drift(self):
        baseline={k:np.zeros(2) for k in q.TOLERANCES}
        q.check_values(baseline,baseline,'same')
        for value in (np.zeros((1,2)),np.array([np.nan,0.]),np.array([.001,0.])):
            actual=dict(baseline,ee_xy=value)
            with self.assertRaises(ValueError):q.check_values(actual,baseline,'bad')

    def test_camera_order_and_health_cannot_be_replaced_by_same_shape(self):
        window=[dict(cam_top=np.array([i]),cam_side=np.array([i+2])) for i in range(2)]
        def stats(array,config):return dict(sha256=str(int(array[0])),healthy=True)
        expected=[{k:stats(v,{}) for k,v in frame.items()} for frame in window]
        with patch('research.perception_lifecycle.probe.camera_stats',stats):
            q.check_cameras(window,expected,{})
            with self.assertRaisesRegex(ValueError,'signature'):q.check_cameras(window,list(reversed(expected)),{})

    def test_an_authorization_flag_alone_cannot_start_native_execution(self):
        value=dict(schema='student-state636-qualification-v1',cases=list(q.CASES),caps=q.CAPS,
                   state_id=q.STATE_ID,status='DRAFT_NOT_AUTHORIZED',launch_authorized=True,
                   authorization_source=None,sources={})
        value['digest']=q.digest(value)
        p=self.run/'draft.json';q.common.write_json(p,value)
        with self.assertRaisesRegex(ValueError,'explicit user authorization'):
            q.execute(self.run/'native',p)
        self.assertFalse((self.run/'native').exists())

    def test_tampered_contract_is_rejected_before_native_work(self):
        p=self.run/'bad.json';q.common.write_json(p,dict(digest='not-real'))
        with self.assertRaisesRegex(ValueError,'digest'):q.execute(self.run/'native',p)
        self.assertFalse((self.run/'native').exists())

    def test_exact_run_binding_prevents_budget_reset_in_another_run(self):
        proposed=self.run/'other'
        with patch.object(q,'contract',return_value={'run':str((self.run/'bound').relative_to(q.ROOT))}):
            with self.assertRaisesRegex(ValueError,'different exact run'):
                q.execute(proposed,self.run/'unused.json')
        self.assertFalse(proposed.exists())

    def test_pause_does_not_pollute_completed_or_unrelated_runs(self):
        q.common.write_json(self.run/'MANIFEST.json',{'state_id':q.STATE_ID})
        q.common.write_json(self.run/'RESULT.json',{'status':'PASS'})
        with self.assertRaisesRegex(ValueError,'retained'):q.request_pause(self.run)
        self.assertFalse((self.run/'STOP').exists())
        (self.run/'RESULT.json').unlink()
        q.common.write_json(self.run/'MANIFEST.json',{'state_id':'other'})
        with self.assertRaisesRegex(ValueError,'not this'):q.request_pause(self.run)
        self.assertFalse((self.run/'STOP').exists())
        q.common.write_json(self.run/'MANIFEST.json',{'state_id':q.STATE_ID})
        q.request_pause(self.run)
        self.assertTrue((self.run/'STOP').is_file())

    def test_replay_checks_every_state_and_copies_exact_postcut_chunk(self):
        # A deterministic synthetic backend exercises the entire replay/copy
        # path. It supplies no native MuJoCo or historical scientific evidence.
        from test_teacher_state_effect import Backend
        from research.teacher_state_effect import branch
        class ReplayBackend(Backend):
            def __init__(self):
                super().__init__()
                self.env.current_step=0
                self.env.max_steps=1000
                original=self.env.step
                def enrich(obs):
                    obs.update({n:float(obs['joint'][j]) for j,n in enumerate(q.common.STATE_NAMES)})
                    obs['cam_top']=np.full((2,2,3),self.env.current_step%255,dtype=np.uint8)
                    obs['cam_side']=obs['cam_top'].copy()
                    return obs
                self.env._obs=enrich(self.env._obs)
                def step(action):
                    obs,reward,done,truncated,info=original(action)
                    return enrich(obs),reward,done,truncated,info
                self.env.step=step
            def reset(self,condition,seed):
                if seed!=20300005:raise ValueError('wrong fixed reset')
                return self.env._obs
        actions=np.full((642,2),.1,dtype=np.float32)
        reference=ReplayBackend();values=[branch.truth(reference,reference.env._obs)]
        for action in actions:
            obs,*_=reference.env.step(action);values.append(branch.truth(reference,obs))
        model='candidate_6101'
        arrays={model+'__'+k:np.asarray([v[k] for v in values]) for k in q.TOLERANCES}
        arrays[model+'__action_xy']=actions
        def stats(array,config):return dict(sha256=str(int(array.flat[0])),healthy=True)
        expected=[{k:dict(sha256=str(t%255),healthy=True) for k in ('cam_top','cam_side')} for t in (635,636)]
        case=dict(model=model,receipt='fixture-only.json',camera_receipts=expected,
                  joint_window=arrays[model+'__joint_state'][635:637].tolist(),endpoint_sha256='fixture')
        row=dict(initial_state_sha256='initial',cut_physical_sha256='cut')
        def physical(backend):return ('initial' if backend.env.current_step==0 else 'cut',{})
        ledger=q.Ledger(self.run,'fixture',lambda:0.)
        callbacks=[]
        with patch.object(q.common,'read_json',return_value={'row':row}), \
             patch('research.fte_followup.recovery_validation.physical_initial_state',physical), \
             patch('research.perception_lifecycle.probe.camera_stats',stats):
            result,trace=q.qualify_case(ReplayBackend(),case,arrays,ledger,{},lambda m,s:callbacks.append(s))
        self.assertEqual(ledger.state['controls'],648)
        self.assertEqual(ledger.state['resets'],1)
        self.assertEqual(callbacks,list(range(6,637,6)))
        self.assertEqual(result['prefix_controls'],636)
        self.assertTrue(np.array_equal(trace['copy0__integration'],trace['copy1__integration']))
        self.assertTrue(np.array_equal(trace['copy0__action_xy'],actions[636:642]))
        q.validate_unit(case,result,trace,arrays)
        with self.assertRaisesRegex(ValueError,'identity'):
            q.validate_unit(case,dict(result,model='candidate_6102'),trace,arrays)
        damaged=dict(trace,copy1__action_xy=trace['copy1__action_xy']+.01)
        with self.assertRaisesRegex(ValueError,'copy drift'):
            q.validate_unit(case,result,damaged,arrays)
        # A mismatch at an intermediate boundary must stop before case commit.
        arrays[model+'__ee_xy'][629,0]+=.01
        ledger2=q.Ledger(self.run/'mismatch','fixture',lambda:0.)
        with patch.object(q.common,'read_json',return_value={'row':row}), \
             patch('research.fte_followup.recovery_validation.physical_initial_state',physical):
            with self.assertRaisesRegex(ValueError,'629.*ee_xy'):
                q.qualify_case(ReplayBackend(),case,arrays,ledger2,{},lambda *args:None)


if __name__=='__main__':unittest.main()
