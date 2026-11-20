"""CPU fixtures: accounting, query identity, fault recovery and complete paths.

Synthetic byte codec and environment only. No CUDA/MuJoCo/model acceptance.
"""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np

from research.control_transfer_teacher import config, runtime as r, runner as m
from research.control_induced_transfer import native_entry
from research.skill_recovery import common
from test_control_induced_native_entry import FakeData, FakeEnv, FakeMJ
from test_student636_teacher import Teacher


class Data(FakeData):
    def __init__(self):
        super().__init__()
        self.mocap_pos = np.zeros((1, 3))
    def __getstate__(self):
        return json.dumps(dict(values=self.values.tolist(), cached_pixel=self.cached_pixel,
                               mocap_pos=self.mocap_pos.tolist())).encode()
    def __setstate__(self, raw):
        v = json.loads(raw)
        self.values = np.asarray(v['values'])
        self.cached_pixel = v['cached_pixel']
        self.mocap_pos = np.asarray(v['mocap_pos'])


class Env(FakeEnv):
    def __init__(self, start=984, success_at=None):
        super().__init__()
        self.current_step = start
        self.data = Data()
        self._obs = self.get_observation()
        self.success_at = success_at
        self.mocap_id = 0
    def step(self, action):
        self.data.mocap_pos[0, :2] = action
        self.data.values[0] += float(action[0])
        self.current_step += 1
        self.data.cached_pixel += 1
        obs = self.get_observation()
        success = self.success_at is not None and self.current_step >= self.success_at
        return obs, 0, success, self.current_step >= 1000, {}


class Backend:
    def __init__(self, start=984, success_at=None):
        self.env, self.mj = Env(start, success_at), FakeMJ()
    def truth(self, obs):
        success = self.env.success_at is not None and self.env.current_step >= self.env.success_at
        return dict(block_xy=self.env.data.values[:2].copy(), target_xy=np.ones(2),
            ee_xy=self.env.data.mocap_pos[0, :2].copy(), joint_state=np.arange(5.),
            dxy=.01 if success else .03, yaw_error_deg=3. if success else 10.,
            block_yaw=.05 if success else .2, target_yaw=0.)


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=common.ROOT / '.runtime', prefix='test_new_teacher_')
        self.root = Path(self.tmp.name)
        self.run = self.root / 'run'
        self.case = dict(key='6101|recovery|1', cut_step=984)
        self.cfg = dict(digest='fixture', caps=dict(config.CAPS), cap_seconds=2700,
            teacher_weights_sha256='a'*64, camera_health=dict(min_std_uint8=0, max_zero_fraction=1),
            source_run=str(self.root / 'source'), scope='fixture')
        self.clock = [0.]
        self.wall = [1000.]
        self.ledger = r.Ledger(self.run, self.cfg, clock=lambda:self.clock[0], wall=lambda:self.wall[0])
        self.b = Backend()
        self.window = [copy.deepcopy(self.b.env._obs), copy.deepcopy(self.b.env._obs)]
    def tearDown(self): self.tmp.cleanup()
    def query(self, teacher, window=None, getter=None):
        return r.teacher_query(self.run, self.cfg, self.case, self.b,
            self.window if window is None else window, self.ledger, getter or (lambda:teacher))
    def source(self):
        packet = native_entry.capture(self.b, self.window, pending_actions=[])
        common.episode_unit(self.root/'source', 'cuts', self.case['key'], row={}, arrays=native_entry.arrays(packet))
        return packet
    def shape(self):
        c = dict(schema='control-transfer-teacher-v1', run=config.RUN.relative_to(config.ROOT).as_posix(),
            cases=[dict(key=k,cut_step=s) for k,s in config.CASES], caps=dict(config.CAPS), cap_seconds=2700,
            scheduler='DDPM', nfe=100, raw_slice=[1,7], end_step=1000, success_dxy_m=.015,
            success_yaw_deg=5., new_reset_ids=0, reset_calls=0, optimizer_updates=0,
            automatic_downstream=False, attempts_per_chunk=2, launch_authorized=False, status='PREPARED_NOT_AUTHORIZED')
        c['digest']=config.digest(c)
        return c
    def test_draft_denied_before_any_backend_or_run_creation(self):
        c=self.shape()
        with self.assertRaisesRegex(ValueError, 'human launch'):
            config.validate(c, authorized=True)
        for field,value in [('caps',dict(config.CAPS,queries=225)),('nfe',50),('raw_slice',[0,6]),('automatic_downstream',True)]:
            altered=copy.deepcopy(c);altered[field]=value
            altered['digest']=config.digest({k:v for k,v in altered.items() if k!='digest'})
            with self.assertRaisesRegex(ValueError,'scope changed'):config.shape(altered)
    def test_cache_avoids_second_sampling_or_model_creation(self):
        t=Teacher();key,x=self.query(t)
        _,y=self.query(t,getter=lambda:self.fail('cached query constructed teacher'))
        self.assertTrue(np.array_equal(x,t.raw[1:7]));self.assertTrue(np.array_equal(x,y))
        self.assertEqual(t.calls,1);self.assertEqual(self.ledger.state['queries'],1)
    def test_cache_rejects_pixels_integration_native_codec_and_seed(self):
        self.query(Teacher())
        changed=copy.deepcopy(self.window);changed[0]['cam_top'][0,0,0]=9
        with self.assertRaisesRegex(ValueError,'identity changed'):self.query(Teacher(),window=changed)
        self.b.env.data.values[0]+=1
        with self.assertRaisesRegex(ValueError,'identity changed'):self.query(Teacher())
        self.b.env.data.values[0]-=1;self.b.env.data.cached_pixel+=1
        with self.assertRaisesRegex(ValueError,'identity changed'):self.query(Teacher())
        self.b.env.data.cached_pixel-=1;self.cfg['teacher_weights_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'identity changed'):self.query(Teacher())
    def test_reserved_unknown_output_never_resampled(self):
        t=Teacher(raw=np.zeros((16,2),dtype=np.float64))
        with self.assertRaisesRegex(ValueError,'float32'):self.query(t)
        with self.assertRaisesRegex(ValueError,'uncommitted'):self.query(t)
        self.assertEqual(t.calls,1);self.assertEqual(self.ledger.state['queries'],1)
    def test_stop_inside_sampling_preserves_output_before_pause(self):
        t=Teacher(after=lambda:(self.run/'STOP').write_text('fixture'))
        with self.assertRaises(r.Paused):self.query(t)
        self.assertIsNone(self.ledger.state['pending_query'])
        self.assertEqual(len(list((self.run/'units/queries').glob('*.json'))),1)
        (self.run/'STOP').unlink()
        self.query(t,getter=lambda:self.fail('resampled after STOP'))
        self.assertEqual(t.calls,1)
    def test_committed_query_with_stale_pending_marker_reconciles(self):
        key,_=self.query(Teacher());saved=common.episode_unit(self.run,'queries',key)
        self.ledger.state['pending_query']=dict(key=key,row=saved[0]);self.ledger.save()
        self.ledger.reconcile_query();self.assertIsNone(self.ledger.state['pending_query'])
    def test_caps_and_two_charged_chunk_attempts(self):
        self.ledger.state['queries']=224;t=Teacher()
        with self.assertRaises(r.Exhausted):self.query(t)
        self.assertEqual(t.calls,0)
        self.ledger.begin_chunk('x');self.ledger.reserve('controls')
        self.ledger.begin_chunk('x');self.ledger.reserve('controls')
        with self.assertRaises(r.Exhausted):self.ledger.begin_chunk('x')
        self.assertEqual(sum(self.ledger.state['control_attempts'].values()),2)
        self.ledger.state['controls']=1340
        with self.assertRaises(r.Exhausted):self.ledger.reserve('controls')
    def test_clean_pause_excludes_wait_but_crash_gap_is_charged(self):
        self.clock[0]=5;self.ledger.close();self.wall[0]+=1000
        clean=r.Ledger(self.run,self.cfg,clock=lambda:self.clock[0],wall=lambda:self.wall[0])
        self.assertEqual(clean.state['spent_seconds'],5)
        clean.save();self.wall[0]+=30;self.clock[0]+=30
        crashed=r.Ledger(self.run,self.cfg,clock=lambda:self.clock[0],wall=lambda:self.wall[0])
        self.assertEqual(crashed.state['spent_seconds'],35)
        self.clock[0]+=2700
        with self.assertRaises(r.Exhausted):crashed.boundary()
    def test_two_slot_checkpoint_survives_replaced_corrupt_slot(self):
        packet=self.source()
        r.checkpoint(self.run,self.cfg,self.case,0,packet,{},[])
        r.checkpoint(self.run,self.cfg,self.case,1,packet,{},[])
        r.checkpoint(self.run,self.cfg,self.case,2,packet,{},[])
        self.assertEqual(r.load_checkpoint(self.run,self.cfg,self.case)[0]['revision'],2)
        key=hashlib.sha256(self.case['key'].encode()).hexdigest()+':0'
        stem=hashlib.sha256(key.encode()).hexdigest()
        (self.run/'units/checkpoints'/(stem+'.npz')).write_bytes(b'interrupted')
        self.assertEqual(r.load_checkpoint(self.run,self.cfg,self.case)[0]['revision'],1)
    def test_complete_failure_keeps_full_horizon_and_true_last_four_lanes(self):
        self.source();t=Teacher()
        row=m.continue_case(self.run,self.cfg,self.case,self.b,self.ledger,lambda:t)
        self.assertFalse(row['success']);self.assertEqual(row['last_step'],1000)
        self.assertEqual([q['lanes'] for q in row['query_executions']],[6,6,4])
        self.assertEqual(self.ledger.state['controls'],16);self.assertEqual(t.calls,3)
    def test_first_joint_success_stops_at_exact_lane(self):
        self.b=Backend(success_at=991);self.window=[copy.deepcopy(self.b.env._obs)]*2
        self.source();row=m.continue_case(self.run,self.cfg,self.case,self.b,self.ledger,lambda:Teacher())
        self.assertTrue(row['success']);self.assertEqual(row['controls'],7)
        self.assertEqual(row['first_success_absolute_step'],991)
    def test_pause_resume_skips_executed_chunk_and_reuses_fixed_native_state(self):
        self.source();t=Teacher();real_checkpoint=r.checkpoint
        def after(*args,**kw):
            real_checkpoint(*args,**kw)
            if args[3]==1:(self.run/'STOP').write_text('pause after first H6')
        with patch.object(m,'checkpoint',side_effect=after):
            with self.assertRaises(r.Paused):m.continue_case(self.run,self.cfg,self.case,self.b,self.ledger,lambda:t)
        self.assertEqual(self.ledger.state['controls'],6);self.assertEqual(t.calls,1)
        self.ledger.close();(self.run/'STOP').unlink()
        ledger=r.Ledger(self.run,self.cfg)
        fresh=Backend();row=m.continue_case(self.run,self.cfg,self.case,fresh,ledger,lambda:t)
        self.assertEqual(row['controls'],16);self.assertEqual(ledger.state['controls'],16)
        self.assertEqual(t.calls,3);self.assertEqual(ledger.state['restores'],2)
    def test_crash_mid_chunk_replays_cached_query_and_charges_wasted_actions(self):
        self.source();t=Teacher();real=self.b.env.step;calls=[0]
        def crash(action):
            calls[0]+=1
            if calls[0]==3:raise RuntimeError('fixture abrupt physical failure')
            return real(action)
        self.b.env.step=crash
        with self.assertRaisesRegex(RuntimeError,'abrupt'):m.continue_case(self.run,self.cfg,self.case,self.b,self.ledger,lambda:t)
        self.assertEqual(self.ledger.state['controls'],3);self.assertEqual(t.calls,1)
        row=m.continue_case(self.run,self.cfg,self.case,Backend(),self.ledger,lambda:t)
        self.assertEqual(row['controls'],16);self.assertEqual(self.ledger.state['controls'],19)
        self.assertEqual(t.calls,3)
    def test_monitor_extended_keys_are_read_only(self):
        from research.p1_closeout.monitor import key_is_quit
        for key in (b'F',b'P',b'R',b'\xe0',b'\x00'):
            values=iter([key,b'P']);self.assertFalse(key_is_quit(lambda:next(values)))
        self.assertTrue(key_is_quit(lambda:b'Q'))
    def test_live_worker_refused_before_manifest_or_state_mutation(self):
        with patch.object(config,'validate',return_value=self.cfg), patch.object(config,'RUN',self.run), patch.object(common,'owner_alive',return_value=True):
            with self.assertRaisesRegex(ValueError,'live worker retained'):m.execute(self.cfg)
        self.assertFalse((self.run/'MANIFEST.json').exists())
        self.assertFalse((self.run/'PIPELINE_STATE.json').exists())
    def test_insufficient_next_chunk_allowance_stops_before_extra_teacher_query(self):
        self.source();t=Teacher();self.ledger.state['controls']=1339
        with self.assertRaisesRegex(r.Exhausted,'next H6 block'):
            m.continue_case(self.run,self.cfg,self.case,self.b,self.ledger,lambda:t)
        self.assertEqual(t.calls,0)
        self.assertFalse((self.run/'units/continuations').exists())
    def test_dispatch_interrupted_before_manifest_can_resume_same_ready_run(self):
        from research.control_transfer_teacher import control
        frozen=self.root/'frozen.json';common.write_json(frozen,self.cfg)
        common.write_json(self.run/'PIPELINE_STATE.json',dict(status='READY',contract_digest='fixture'))
        with patch.object(config,'RUN',self.run),patch.object(config,'FROZEN',frozen),patch.object(config,'validate',return_value=self.cfg),patch.object(common,'worker_session',return_value=nullcontext()),patch.object(control.subprocess,'run',return_value=SimpleNamespace(stdout='12345\n')) as dispatch,patch('psutil.Process',return_value=SimpleNamespace(create_time=lambda:123.5)):
            # This fixture was initialized with a ledger; remove only that
            # synthetic file to model a dispatch that never started a worker.
            (self.run/'budget_ledger.json').unlink()
            control.main(['resume','--authorization-source','fixture human instruction'])
        self.assertEqual(dispatch.call_count,1)
        request=common.read_json(next(self.run.glob('DISPATCH_REQUEST_*.json')))
        self.assertEqual(request['args'],['control-transfer-teacher','worker'])
        self.assertFalse((self.run/'MANIFEST.json').exists())
    def test_ledger_without_manifest_refuses_resume_and_dispatch(self):
        from research.control_transfer_teacher import control
        frozen=self.root/'frozen.json';common.write_json(frozen,self.cfg)
        common.write_json(self.run/'PIPELINE_STATE.json',dict(status='READY',contract_digest='fixture'))
        with patch.object(config,'RUN',self.run),patch.object(config,'FROZEN',frozen),patch.object(config,'validate',return_value=self.cfg),patch.object(common,'worker_session',return_value=nullcontext()),patch.object(control.subprocess,'run') as dispatch:
            with self.assertRaisesRegex(ValueError,'ledger without manifest'):
                control.main(['resume','--authorization-source','fixture human instruction'])
        dispatch.assert_not_called()


if __name__=='__main__':unittest.main()
