"""Fake-runtime qualification tests; no physics, model weights or provider calls."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.ab_a import native_interface as worker
from research.ab_a.proposals import JOINTS


class FakeEnv:
    def __init__(self, scene, max_steps=1000):
        self.max_steps = max_steps
        self.current_step = 0
        self.sign_home_xy = np.array([.25, 0.])
        self.sign_body, self.mocap_id = 0, 0
        self.target_xy = None
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), body_pos=np.zeros((1, 3)))
        self.data = SimpleNamespace(mocap_pos=np.zeros((1, 3)))

    def observation(self, step=None):
        step = self.current_step if step is None else step
        return {"cam_top": np.full((224, 224, 3), step, dtype=np.uint8),
                "cam_side": np.full((224, 224, 3), step+1, dtype=np.uint8),
                **dict.fromkeys(JOINTS, float(step))}

    def reset(self, seed):
        self.current_step = 0
        self.model.body_pos[0, :2] = self.sign_home_xy if self.target_xy is None else self.target_xy
        return self.observation(), {}

    def step(self, action):
        self.current_step += 1
        self.data.mocap_pos[0, :2] = action
        return self.observation(), 0, False, False, {"dxy": .1, "dyaw": 10., "success": False}

    def close(self):
        pass


class FakePolicy:
    def chunk(self, history, return_feature=False):
        step = history[-1][JOINTS[0]]
        embedding = np.full(266, step, dtype=np.float32)
        actions = np.array([[.25+step*1e-4+lane*1e-5, 0.] for lane in range(6)], dtype=np.float32)
        return (embedding, actions) if return_feature else actions


class FakeCodec:
    @staticmethod
    def integration(env, mj):
        return np.concatenate(([env.current_step], env.model.body_pos[0], env.data.mocap_pos[0]))

    @staticmethod
    def capture(env, mj, history, pending, *, binding, query_rng, counters):
        return dict(step=env.current_step, body=env.model.body_pos.tolist(), action=env.data.mocap_pos.tolist(),
                    pending=pending.tolist(), binding=binding, query_rng=query_rng, counters=counters)

    @staticmethod
    def save(path, packet, max_bytes):
        worker.commit(path, packet)
        if path.stat().st_size > max_bytes:
            raise RuntimeError("fake cap exceeded")
        return worker.sha(path)

    @staticmethod
    def load(path, checksum):
        if worker.sha(path) != checksum:
            raise ValueError("fake snapshot hash differs")
        return worker.read(path)

    @staticmethod
    def restore(env, mj, packet, *, binding):
        if packet["binding"] != binding:
            raise ValueError("foreign snapshot")
        env.current_step = packet["step"]
        env.model.body_pos[:] = packet["body"]
        env.data.mocap_pos[:] = packet["action"]
        return [env.observation(env.current_step-1), env.observation()], np.asarray(packet["pending"], dtype=np.float32).reshape(-1, 2), packet


def spec():
    return dict(run_id="fixture", binding="bound-fixture", scene="fake.xml", deadline_monotonic=time.monotonic()+60,
        min_free_bytes=0, adoption_period=8, active_rng_seed=9281, shadow_rng_seed=9381,
        capture_xy_m=[.25, 0.], action_bounds_m=[[.075, -.17], [.39, .17]],
        roots=[dict(reset_seed=seed, condition="home" if i < 5 else "target_x_m020") for i, seed in enumerate(worker.SEEDS)],
        limits=dict(initial_controls=67, controls=512, new_controls=445, physics_steps=25600,
                    resets=8, restores=17, renders=500, active_queries=432, shadow_queries=216, updates=0))


class NativeInterfaceTests(unittest.TestCase):
    def setUp(self):
        # All temporary evidence stays inside the explicitly writable project.
        self.folder = tempfile.TemporaryDirectory(prefix="a02-fake-", dir=Path(__file__).resolve().parents[2])
        self.root = Path(self.folder.name)
        self.ambient = patch.object(worker, "ambient", return_value={"fixture": 1})
        self.restore = patch.object(worker, "restore_ambient")
        self.ambient.start()
        self.restore.start()

    def tearDown(self):
        self.restore.stop()
        self.ambient.stop()
        self.folder.cleanup()

    def test_complete_cross_process_pause_preserves_queue_costs_and_shadow_parity(self):
        contract = spec()
        original_commit = worker.commit

        def controller_commit(path, value):
            original_commit(path, value)
            if path.name == "PAUSE_READY.json":
                original_commit(self.root / "STOP.json", dict(value, cause="fixture scoped STOP"))

        policies = {seed: FakePolicy() for seed in (6101, 6102)}
        with patch.object(worker, "commit", side_effect=controller_commit), patch.object(worker.os, "getpid", return_value=111):
            self.assertEqual(worker.run(contract, self.root, "start", FakeEnv, None, FakeCodec, policies), 75)
        paused = worker.read(self.root / "PAUSED.json")
        saved = worker.read(self.root / "PAUSED_CONTROLLER.json")
        self.assertEqual(saved["counters"]["control_count"], 13)
        self.assertEqual(len(saved["trace"]), 13)
        self.assertEqual(worker.sha(self.root / "PAUSED_CONTROLLER.json"), paused["controller_sha256"])
        self.assertEqual(len(worker.read(self.root / "PAUSED_NATIVE.npz")["pending"]), 1)
        (self.root / "STOP.json").rename(self.root / "STOP_CONSUMED.json")
        with patch.object(worker.os, "getpid", return_value=222):
            self.assertEqual(worker.run(contract, self.root, "resume", FakeEnv, None, FakeCodec, policies), 0)
        matrix = worker.read(self.root / "MATRIX.json")
        self.assertEqual(matrix["status"], "A02_NATIVE_INTERFACE_PASS_ENGINEERING_ONLY")
        self.assertEqual(matrix["counts"], dict(controls=507, physics_steps=25350, resets=8, renders=465,
            restores=17, active_queries=432, shadow_queries=216, optimizer_updates=0))
        self.assertEqual(len(matrix["cases"]), 8)
        for case in range(8):
            baseline = worker.read(self.root / f"CASE_{case}_COPY_0.json")
            shadow = worker.read(self.root / f"CASE_{case}_COPY_1.json")
            self.assertEqual(baseline["trace"], shadow["trace"])
            self.assertEqual(baseline["controller_counters"]["shadow_query_count"], 0)
            self.assertEqual(shadow["controller_counters"]["shadow_query_count"], 27)
            self.assertTrue(any(row["lane"] > 0 for row in baseline["trace"]))
            self.assertTrue(any(row["reason"] == "FORCED_NO_LEGAL_OLD" for row in baseline["trace"][1:]))

    def test_unknown_operation_refuses_resume_and_new_allowance_is_enforced(self):
        contract = spec()
        budget = worker.Budget(self.root, contract, False)
        budget.reserve("uncommitted control", controls=1, physics_steps=50)
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            worker.Budget(self.root, contract, True)
        budget.completed()
        contract["limits"]["new_controls"] = 1
        with self.assertRaisesRegex(RuntimeError, "New-control"):
            budget.reserve("over allowance", controls=1)
        self.assertIsNone(worker.read(self.root / "BUDGET.json")["pending"])

    def test_antipodal_diagnostic_yaw_does_not_override_native_failure(self):
        info = dict(dxy=0., dyaw=0., success=False)
        worker.verify_terminal(False, info, None)
        worker.verify_terminal(False, info, None, success_predicate=lambda env: False)
        with self.assertRaisesRegex(ValueError, "terminal"):
            worker.verify_terminal(True, info, None)

    def test_controller_restores_history_bank_and_independent_rng_streams(self):
        env = FakeEnv("fake")
        env.current_step = 3
        history = [env.observation(2), env.observation(3)]
        bank = worker.PlanBank()
        bank.add(worker.PlanSpec("old", 1, 1, ((.25, 0.),)*6, "fixture"))
        state = worker.Controller(worker.window(history, 3), bank, "old", worker.CounterLedger(),
            np.random.default_rng(123), np.random.default_rng(456), [])
        packet = json.loads(json.dumps(state.packet()))
        restored = worker.controller_from(packet, history, 3)
        self.assertEqual(state.policy_rng.integers(100000), restored.policy_rng.integers(100000))
        self.assertEqual(state.shadow_rng.integers(100000), restored.shadow_rng.integers(100000))
        self.assertEqual(restored.bank.get("old").lane_at(3), 2)
        self.assertEqual(worker.pending_actions(restored).shape, (4, 2))
        packet["observation_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "history"):
            worker.controller_from(packet, history, 3)

    def test_illegal_query_is_charged_and_never_becomes_control(self):
        class InvalidPolicy(FakePolicy):
            def chunk(self, history, return_feature=False):
                features, actions = super().chunk(history, return_feature=True)
                actions[0, 0] = 4.
                return features, actions

        contract = spec()
        budget = worker.Budget(self.root, contract, False)
        env = FakeEnv("fake")
        state = worker.Controller(worker.window([env.observation(), env.observation()], 0),
            worker.PlanBank(), None, worker.CounterLedger(), np.random.default_rng(1), np.random.default_rng(2), [])
        with self.assertRaisesRegex(ValueError, "CODE_NOT_QUALIFIED"):
            worker.propose(InvalidPolicy(), state, budget, 0)
        self.assertEqual(budget.counts["active_queries"], 1)
        self.assertEqual(budget.counts["controls"], 67)
        self.assertEqual(state.counters.invalid_count, 1)
        self.assertIsNotNone(budget.value["pending"])


if __name__ == "__main__":
    unittest.main()
