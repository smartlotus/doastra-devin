"""Synthetic interface fixture, never physical evidence or native qualification."""
from contextlib import nullcontext
from dataclasses import replace
import numpy as np
from manipulation_lab.specs import Truth, SuccessTracker
from semantics import WorkspaceActionRejected


class FakeBackend:
    synthetic = True

    def __init__(self, plan, *, fault=None, stop_before=None):
        self.plan, self.fault, self.stop_before = plan, fault, stop_before
        self.identity = {'synthetic': True, 'native_calls': 0, 'model_calls': 0,
                         'fixture': 'algebraic target follower, no simulator'}
        self.constructed = 0

    def hooks(self, journal):
        return nullcontext()

    def boundary(self, run, index):
        self.run = run
        if index == self.stop_before:
            (run/'STOP').write_text('synthetic boundary injection', encoding='utf-8')

    def construct(self, spec, unit, journal):
        self.constructed += 1
        reference = next(x for x in self.plan['inputs'] if x['root'] == unit['root'])['initial_state_reference']
        return FakeEnv(self, spec, reference, journal)


class FakeEnv:
    def __init__(self, backend, spec, ref, journal):
        self.backend, self.spec, self.ref, self.j = backend, spec, ref, journal
        self.step_count = 0
        self.tracker = SuccessTracker(spec)
        self.target = np.array(ref['ee_pose'][:3])
        for k, n in [('sim_model_allocations', 1), ('persistent_MjData_allocations', 2), ('renderer_allocations', 1)]:
            journal.hit(k, n)

    def reset(self, seed):
        for key in ['mj_resetData', 'IK_calls']:
            self.j.hit(key)
        self.j.hit('RGB_render_calls', 2)
        self.j.hit('renderer_update_scene', 2)
        self.current = Truth(object_pose=np.array(self.ref['object_pose']),
            goal_pose=np.array(self.ref['goal_pose']), ee_pose=np.array(self.ref['ee_pose']),
            linear_speed=0., angular_speed=0., fixed_contact=False, moving_contact=False,
            table_contact=True, jaw_open=True)
        if self.backend.fault == 'initial':
            self.current.object_pose[0] += .001
        return self.observation()

    def observation(self):
        return {'observation.state': np.array(self.ref['observation.state']),
                'observation.images.cam_top': np.zeros((128, 128, 3), np.uint8),
                'observation.images.cam_side': np.zeros((128, 128, 3), np.uint8)}

    def truth(self):
        return self.current

    def step(self, action):
        fault = self.backend.fault
        if self.step_count == 2:
            if fault == 'reject':
                raise WorkspaceActionRejected('Action leaves the development workspace')
            if fault == 'unknown':
                raise RuntimeError('synthetic interrupted native operation')
            if fault == 'stop':
                (self.backend.run/'STOP').write_text('synthetic mid-step injection', encoding='utf-8')
            if fault == 'overcap':
                self.j.hit('mj_step', 51)
        self.j.hit('IK_calls')
        self.j.hit('mj_step', 50)
        self.j.hit('RGB_render_calls', 2)
        self.j.hit('renderer_update_scene', 2)
        self.target = self.target + action[:3]*self.spec.max_delta
        ee = self.current.ee_pose.copy()
        ee[:3] = self.target
        obj = self.current.object_pose.copy()
        closed = bool(action[3] > 0)
        if closed:
            obj[:3] = self.target
        elif self.tracker.lifted:
            obj[:3] = [*self.current.goal_pose[:2], .012]
        self.current = replace(self.current, object_pose=obj, ee_pose=ee,
            fixed_contact=closed, moving_contact=closed, jaw_open=not closed,
            table_contact=bool(obj[2] <= .016), linear_speed=0., angular_speed=0.)
        self.step_count += 2 if fault == 'clock' and self.step_count == 2 else 1
        self.tracker.update(self.current)
        return self.observation(), 0., self.tracker.success, self.step_count >= 240, {}

    def close(self):
        self.j.hit('renderer_close')
