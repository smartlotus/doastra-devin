import copy
import json
from types import SimpleNamespace
import unittest
import numpy as np
from research.skill_recovery.common import STATE_NAMES
from research.control_induced_transfer import native_entry


class FakeMJ:
    mjtState=SimpleNamespace(mjSTATE_INTEGRATION=1)
    def mj_stateSize(self,model,signature):return 130
    def mj_getState(self,model,data,out,signature):out[:]=data.values
    def mj_setState(self,model,data,state,signature):data.values[:]=state
    def mj_forward(self,model,data):pass


class FakeData:
    def __init__(self):self.values=np.arange(130,dtype=float);self.cached_pixel=0
    def __getstate__(self):return json.dumps({'values':self.values.tolist(),'cached_pixel':self.cached_pixel}).encode()
    def __setstate__(self,raw):
        s=json.loads(raw);self.values=np.asarray(s['values']);self.cached_pixel=s['cached_pixel']


class FakeEnv:
    def __init__(self):
        self.model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.zeros((2,4)))
        self.data=FakeData()
        self.current_step=636;self.max_steps=1000;self.target_xy=np.zeros(2)
        self.np_random=np.random.default_rng(123)
        self.bad_render=False;self.render_calls=0;self._obs=self.get_observation()
    def get_observation(self):
        self.render_calls+=1
        p=1 if self.bad_render else self.data.cached_pixel
        self._obs={'cam_top':np.full((4,4,3),p,dtype=np.uint8),'cam_side':np.ones((4,4,3),dtype=np.uint8),
                   **{k:float(i) for i,k in enumerate(STATE_NAMES)}}
        return self._obs


class NativeEntryTests(unittest.TestCase):
    def setUp(self):self.backend=SimpleNamespace(env=FakeEnv(),mj=FakeMJ())
    def packet(self):return native_entry.capture(self.backend,[copy.deepcopy(self.backend.env._obs)]*2,pending_actions=0)

    def test_no_pending_queue_and_real_history_required(self):
        with self.assertRaises(ValueError):native_entry.capture(self.backend,[self.backend.env._obs]*2,pending_actions=1)
        self.backend.env.current_step=635
        with self.assertRaises(ValueError):self.packet()

    def test_persisted_packet_round_trip(self):
        p=self.packet();q=native_entry.from_arrays(native_entry.arrays(p))
        self.assertTrue(np.array_equal(p['integration'],q['integration']))
        self.assertEqual(p['input_sha256'],q['input_sha256'])

    def test_restore_reconstructs_state_and_actually_observes(self):
        p=self.packet();self.backend.env.data.values[:]=-1;self.backend.env.current_step=800
        charged=[];before=self.backend.env.render_calls
        native_entry.restore(self.backend,p,lambda:charged.append(True))
        self.assertEqual(charged,[True]);self.assertEqual(self.backend.env.current_step,636)
        self.assertEqual(self.backend.env.render_calls,before+1)

    def test_changed_current_pixels_rejected(self):
        p=self.packet();self.backend.env.bad_render=True
        with self.assertRaisesRegex(ValueError,'rerendered'):native_entry.restore(self.backend,p,lambda:None)

    def test_changed_previous_pixels_rejected(self):
        p=self.packet();p['window'][0]['cam_top'][:]=3
        with self.assertRaisesRegex(ValueError,'rerendered'):native_entry.restore(self.backend,p,lambda:None)

    def test_failed_budget_does_not_mutate_state(self):
        p=self.packet();self.backend.env.current_step=800
        def exhausted():raise RuntimeError('fixed cap')
        with self.assertRaises(RuntimeError):native_entry.restore(self.backend,p,exhausted)
        self.assertEqual(self.backend.env.current_step,800)

    def test_derived_render_cache_is_restored_alongside_integration(self):
        p=self.packet();self.backend.env.data.cached_pixel=99
        native_entry.restore(self.backend,p,lambda:None)
        self.assertEqual(self.backend.env.data.cached_pixel,0)

    def test_native_bytes_must_match_before_decoding(self):
        p=self.packet();p['native_data_bytes']+=b'corrupt'
        with self.assertRaisesRegex(ValueError,'bytes changed'):native_entry.restore(self.backend,p,lambda:None)

    def test_authored_goal_none_uses_no_object_array(self):
        self.backend.env.target_xy=None
        data=native_entry.arrays(self.packet())
        self.assertNotEqual(data['target_xy'].dtype,object)
        restored=native_entry.from_arrays(data)
        self.assertIsNone(restored['target_xy'])
        native_entry.restore(self.backend,restored,lambda:None)
        self.assertIsNone(self.backend.env.target_xy)


if __name__=='__main__':unittest.main()
