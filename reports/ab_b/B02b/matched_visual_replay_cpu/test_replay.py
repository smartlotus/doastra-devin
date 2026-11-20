"""Synthetic arithmetic and boundary reconciliation only. No native environment is loaded."""
import io
import json
import tarfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from reports.ab_b.B02b.matched_visual_replay_cpu import replay as worker
from research.ab_b.serving import STATE_NAMES, prepare_history


class MockMj:
    mjtState = SimpleNamespace(mjSTATE_INTEGRATION=1)
    mj_stateSize = staticmethod(lambda *_: 2)

    @staticmethod
    def mj_getState(model, data, values, fields):
        values[:] = [data.time, data.qpos[0]]


class MockEnv:
    max_steps = 1000
    sign_body = 1
    mocap_id = 0

    def __init__(self):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), body_pos=np.zeros((2, 3)))
        self.reset_calls = []
        self.step_calls = []

    def set_state(self, t):
        self.current_step = t
        block = self.data.xpos[0]
        block[0] = t / 1000
        self.data.site_xpos[0, 0] = block[0]
        self.data.time = t / 10
        self.data.qpos[0] = block[0]

    def observation(self):
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        column = self.current_step
        image[0:5, column:column+5, 1] = 110
        image[10:15, 50:55, :2] = 180
        side = np.full_like(image, self.current_step)
        return dict(cam_top=image, cam_side=side, **dict.fromkeys(STATE_NAMES, self.current_step))

    def reset(self, *, seed):
        self.reset_calls.append(seed)
        self.seed = seed
        self.data = SimpleNamespace(
            qpos=np.zeros(1), qvel=np.zeros(1), act=np.zeros(0), ctrl=np.zeros(1),
            mocap_pos=np.zeros((1, 3)), mocap_quat=np.zeros((1, 4)), qacc_warmstart=np.zeros(1),
            xpos=np.array([[0., 0., 0.], [.5, 0., 0.]]),
            site_xpos=np.array([[0., 0., 0.], [.5, 0., 0.]]),
        )
        self.set_state(0)
        return self.observation(), {}

    def step(self, action):
        assert action.dtype == np.float32
        self.step_calls.append(action.copy())
        self.set_state(self.current_step + 1)
        self.data.mocap_pos[0, :2] = action
        dxy = .5 - self.data.xpos[0, 0]
        return (self.observation(), 0., self.seed == 955113006 and self.current_step == 81,
                False, dict(dxy=dxy, dyaw=0.))


def pose_match(*args, **kwargs):
    return False, .5, 0.


def fake_trajectory(root_id, seed, status, source_controls):
    env = MockEnv()
    plan = dict(root_id=root_id, reset_seed=seed, source_status=status, source_controls=source_controls, max_controls=120)
    trace, physics, actions = [], [], []
    previous, _ = env.reset(seed=seed)
    plan["physical_root_sha256"] = worker._physical_reset_sha(env)
    for step in range(min(source_controls, 120) + 1):
        common = dict(step=step, kind="control" if step else "reset")
        if step:
            action = np.array([.2 + step/1000, .1 - step/1000], dtype=np.float32)
            actions.append(action)
            frame, _, term, trunc, info = env.step(action)
            state = dict(success=term, truncated=trunc, dxy_m=info["dxy"], yaw_deg=info["dyaw"])
        else:
            frame = previous
            state = dict(physical_root_sha256=plan["physical_root_sha256"], initially_successful=False,
                         dxy_m=.5, yaw_deg=0.)
        _, observation_sha = prepare_history(previous, frame, previous_step=max(0, step - 1), current_step=step)
        native = worker._array_sha(worker.integration(env, MockMj))
        trace.append(dict(**common, **state, integration_sha256=native, observation_sha256=observation_sha))
        physics.append(dict(**common, time=env.data.time,
                            body_xpos=env.data.xpos.tolist(), site_xpos=env.data.site_xpos.tolist()))
        previous = frame
    return plan, (trace, physics, actions)


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roots, cls.trajectories = map(list, zip(*map(lambda root: fake_trajectory(*root), worker.ROOTS)))

    def run_with_fixture(self, env, **kwargs):
        spec = dict(roots=self.roots, source={"archive": {}})
        with patch.object(worker, "_inputs", return_value=({}, self.trajectories)), \
             patch.object(worker, "_mapping", return_value=([0, 1], [0, 1])):
            return worker.replay(env, MockMj, spec, b"fixture", pose_match=pose_match, **kwargs)

    def test_h6_indexing_and_spend(self):
        env = MockEnv()
        result = self.run_with_fixture(env)
        self.assertEqual(result["status"], "COMPLETE", result["failure"])
        self.assertEqual(result["counts"]["controls"], 201)
        self.assertEqual(result["counts"]["physics_steps_verified"], 10050)
        self.assertEqual(result["counts"]["resets"], 2)
        self.assertEqual(env.reset_calls, [955113006, 955113001])
        success, capped = result["roots"]
        self.assertEqual([len(r["windows"]) for r in result["roots"]], [13, 20])
        self.assertEqual([r["frames"][-1]["step"] for r in result["roots"]], [81, 120])
        self.assertEqual(success["windows"][-1]["frame_steps"], [72, 77, 78])
        self.assertEqual(capped["windows"][-1]["frame_steps"], [114, 119, 120])
        first = success["windows"][0]
        actions = np.asarray(env.step_calls[:6], dtype=np.float64)
        np.testing.assert_array_equal(first["action_features"][1:5], [*actions[0], *actions[-1]])
        np.testing.assert_allclose(first["action_features"][5:7], actions.mean(axis=0), rtol=0, atol=0)
        self.assertAlmostEqual(first["true_progress_m"], .006)
        self.assertEqual(success["frames"][0]["green"]["xy"], [2., 2.])
        self.assertEqual(success["frames"][2]["green"]["xy"], [8., 2.])
        self.assertLess(len(json.dumps(result, allow_nan=False, indent=2).encode()), 128 * 1024)

    def test_history_mismatch_keeps_spend_and_withholds_windows(self):
        class MutatedRgb(MockEnv):
            def step(self, action):
                frame, reward, term, trunc, info = super().step(action)
                if self.current_step == 8:
                    frame["cam_side"][0, 0, 0] ^= 1
                return frame, reward, term, trunc, info

        env = MutatedRgb()
        result = self.run_with_fixture(env)
        self.assertEqual(result["status"], "MISMATCH")
        self.assertEqual(result["failure"]["field"], "observation_sha256")
        self.assertEqual(result["failure"]["step"], 8)
        self.assertEqual(result["counts"]["controls_attempted"], 8)
        self.assertEqual(result["counts"]["controls"], 8)
        self.assertEqual(result["counts"]["physics_steps_reserved"], 400)
        self.assertEqual(result["counts"]["physics_steps_verified"], 350)
        self.assertEqual(result["roots"][0]["last_matched_step"], 7)
        self.assertEqual(result["roots"][0]["windows"], [])
        self.assertEqual(result["roots"][1]["status"], "NOT_RUN")
        self.assertEqual(env.reset_calls, [955113006])

    def test_guard_blocks_next_native_call(self):
        env = MockEnv()
        result = self.run_with_fixture(env, should_stop=lambda: len(env.step_calls) == 3)
        self.assertEqual(result["status"], "PAUSED")
        self.assertEqual(result["failure"]["step"], 4)
        self.assertEqual(result["counts"]["controls_attempted"], 3)
        result = self.run_with_fixture(MockEnv(), deadline=time.monotonic() - 1)
        self.assertEqual(result["status"], "PAUSED")
        self.assertEqual(result["counts"]["resets_attempted"], 0)

    def test_exception_keeps_reservation_without_claiming_completed_work(self):
        class FailedStep(MockEnv):
            def step(self, action):
                if self.current_step == 4:
                    raise RuntimeError("synthetic failure inside step")
                return super().step(action)

        result = self.run_with_fixture(FailedStep())
        self.assertEqual(result["status"], "TECHNICAL_FAILURE")
        self.assertEqual(result["failure"]["step"], 5)
        self.assertEqual(result["counts"]["controls_attempted"], 5)
        self.assertEqual(result["counts"]["controls"], 4)
        self.assertEqual(result["counts"]["physics_steps_reserved"], 250)
        self.assertEqual(result["counts"]["physics_steps_verified"], 200)

    def test_member_pin_and_exact_float32_refuse_corruption(self):
        data = b"member fixture"
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:") as tar:
            info = tarfile.TarInfo("member.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        raw = buffer.getvalue()
        inventory = dict(**worker._proof(raw), members=[dict(path="member.json", **worker._proof(data))])
        self.assertEqual(worker._member_roster(raw, inventory), {"member.json": data})
        inventory["members"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source bytes differ: member.json"):
            worker._member_roster(raw, inventory)
        with self.assertRaisesRegex(ValueError, "not exact finite float32"):
            worker._action([0.2, 0.1], np.asarray(worker.BOUNDS))


if __name__ == "__main__":
    unittest.main()
