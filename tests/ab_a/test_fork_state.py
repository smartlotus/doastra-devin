from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

from numpy.random import default_rng

from research.ab_a.bank import PlanBank
from research.ab_a.fork_state import ForkState, capture_cut, restore_cut
from research.ab_a.interface import PlanSpec
from research.ab_a.ledger import CounterLedger
from research.ab_a.proposals import ObservationWindow, PolicyFrame
from tests.ab_a.test_proposals import observation


def capture_native(backend, history):
    return {"current_step": backend.env.current_step, "window": deepcopy(history)}


def restore_native(backend, packet, charge):
    charge()
    backend.env.current_step = packet["current_step"]
    packet["window"][1]["target_xy"] = (0.8, 0.9)
    return packet["window"]


class ForkStateTests(unittest.TestCase):
    def setUp(self):
        self.backend = SimpleNamespace(env=SimpleNamespace(current_step=3))
        self.restore_count = 0
        bank = PlanBank()
        self.plan = PlanSpec("active", 1, 1, ((0.2, 0.3),) * 6, "fte")
        bank.add(self.plan)
        window = ObservationWindow(PolicyFrame.capture(2, observation(10)), PolicyFrame.capture(3, observation(20)))
        self.state = ForkState(window, bank, "active", CounterLedger(query_count=1), default_rng(8), default_rng(9))
        self.state.policy_rng.random()
        self.state.shadow_rng.random()

    def charge(self):
        self.restore_count += 1

    def restore(self, cut, codec=restore_native):
        return restore_cut(self.backend, cut, restore_native=codec, charge_restore=self.charge)

    def test_roundtrip_preserves_controller_state_and_charges_each_branch(self):
        cut = capture_cut(self.backend, self.state, capture_native=capture_native)
        self.backend.env.current_step = 99
        self.state.ledger.record_query()
        self.state.bank.add(replace(self.plan, plan_id="after-cut"))
        expected_policy_draw = self.state.policy_rng.random()
        expected_shadow_draw = self.state.shadow_rng.random()

        first = self.restore(cut)
        self.assertEqual(self.backend.env.current_step, 3)
        self.assertEqual(first.window, self.state.window)
        self.assertEqual(first.window.observation_sha256, cut.observation_sha256)
        self.assertNotIn("target_xy", first.window.current.model_observation())
        self.assertEqual(first.active_plan_id, "active")
        self.assertEqual(first.bank.get(first.active_plan_id), self.plan)
        self.assertIsNone(first.bank.get("after-cut"))
        self.assertEqual(first.ledger.query_count, 1)
        self.assertEqual(first.shadow_rng.random(), expected_shadow_draw)
        first.shadow_rng.random()
        self.assertEqual(first.policy_rng.random(), expected_policy_draw)
        first.ledger.record_query(shadow=True)
        first.bank.add(replace(self.plan, plan_id="first-only"))

        second = self.restore(cut)
        self.assertEqual(second.ledger.shadow_query_count, 0)
        self.assertIsNone(second.bank.get("first-only"))
        self.assertEqual(second.policy_rng.random(), expected_policy_draw)
        self.assertEqual(second.shadow_rng.random(), expected_shadow_draw)
        self.assertEqual(self.restore_count, 2)

    def test_rejects_changed_restored_history_after_charging(self):
        cut = capture_cut(self.backend, self.state, capture_native=capture_native)

        def changed_frame(backend, packet, charge):
            history = restore_native(backend, packet, charge)
            history[1]["cam_top"][0, 0, 0] = 255
            return history

        with self.assertRaisesRegex(ValueError, "Restored history differs"):
            self.restore(cut, changed_frame)
        self.assertEqual(self.restore_count, 1)
        self.assertEqual(self.restore(cut).window, self.state.window)
        self.assertEqual(self.restore_count, 2)

    def test_rejects_capture_with_invalid_active_identity_or_shared_rng(self):
        with self.assertRaisesRegex(ValueError, "Active plan"):
            capture_cut(self.backend, replace(self.state, active_plan_id="missing"), capture_native=capture_native)
        shared_rng_state = replace(self.state, shadow_rng=self.state.policy_rng)
        with self.assertRaisesRegex(ValueError, "separate RNG"):
            capture_cut(self.backend, shared_rng_state, capture_native=capture_native)
