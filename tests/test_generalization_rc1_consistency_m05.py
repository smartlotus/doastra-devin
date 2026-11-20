"""L1-M05 fixture tests for the RC1 consistency machinery (CPU-only, synthetic experts).

The synthetic world embeds a known truth: the shifted expert equals the home expert plus
the translation, except on a preregistered subset of pairs where reachability forces a
defect.  The validity machinery must recover exactly that structure — weights down-weight
the defect pairs, ESS reflects the effective support, and the weighted loss punishes a
policy that copies translations where the expert does not.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.generalization import rc1_consistency as rc1


def make_episode(n=100, seed=0, base=None, delta=None):
    """Synthetic expert episode; with base+delta it is an exact translation of base."""
    rng = np.random.default_rng(seed)
    dxy = np.linspace(0.08, 0.0, n) + rng.normal(0, 1e-4, n)
    if base is not None:
        actions = base["actions"] + np.asarray(delta)
    else:
        actions = np.stack([rng.uniform(0.1, 0.4, 2) for _ in range(n)])
    return {"actions": actions, "dxy": dxy}


class PairingTests(unittest.TestCase):
    def test_progress_pairing_matches_quantiles_and_masks(self):
        home = make_episode(seed=1)
        shifted = make_episode(seed=2)
        delta = np.array([0.02, -0.01])
        pairs = rc1.pair_by_progress(home, shifted, delta)
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertEqual(set(pair), {"quantile", "home_index", "shifted_index",
                                         "action_home", "action_shifted", "delta",
                                         "mask_alignment", "mask_phase"})
            self.assertTrue(np.array_equal(pair["delta"], delta))

    def test_pairing_refuses_a_non_converging_episode(self):
        bad = {"actions": np.zeros((10, 2)), "dxy": np.linspace(0.0, 0.08, 10)}
        with self.assertRaises(ValueError):
            rc1.pair_by_progress(make_episode(seed=3), bad, np.zeros(2))

    def test_unreachable_window_yields_no_pairs(self):
        home = make_episode(seed=4)
        shifted = make_episode(seed=5)
        with self.assertRaises(ValueError):
            rc1.pair_by_progress(home, shifted, np.zeros(2), window=1e-9)


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.home = make_episode(seed=6)
        self.shifted = make_episode(seed=7)
        self.delta = np.array([0.015, 0.005])
        self.pairs = rc1.pair_by_progress(self.home, self.shifted, self.delta)
        self.defects = rc1.translation_defects(self.pairs)
        self.masks = np.array([float(p["mask_phase"]) for p in self.pairs])
        self.tau = rc1.calibrate_tau(self.defects)

    def test_exact_translation_has_zero_defect_and_full_weight(self):
        base = make_episode(seed=6)
        home = base
        shifted = make_episode(seed=6, base=base, delta=self.delta)
        pairs = rc1.pair_by_progress(home, shifted, self.delta)
        defects = rc1.translation_defects(pairs)
        self.assertTrue(np.allclose(defects, 0.0, atol=1e-9))
        masks = np.array([float(p["mask_phase"]) for p in pairs])
        weights = rc1.validity_weights(defects, rc1.calibrate_tau(defects), masks)
        self.assertTrue(np.allclose(weights, masks))

    def test_large_defects_are_down_weighted_not_deleted(self):
        defects = self.defects.copy()
        defects[0] = np.array([0.2, -0.2])          # reachability-forced deviation
        weights = rc1.validity_weights(defects, self.tau, self.masks)
        self.assertLess(weights[0], weights[-1])
        self.assertGreater(weights[0], 0.0)

    def test_ess_gate_rejects_a_degenerate_pair_set(self):
        weights = rc1.validity_weights(self.defects, self.tau, np.zeros(len(self.defects)))
        verdict = rc1.ess_gate(weights)
        self.assertFalse(verdict["pass"])
        healthy = np.ones(20)
        self.assertTrue(rc1.ess_gate(healthy)["pass"])

    def test_tau_calibration_is_deterministic_and_guarded(self):
        self.assertEqual(self.tau, rc1.calibrate_tau(self.defects))
        with self.assertRaises(ValueError):
            rc1.calibrate_tau(self.defects[:2])
        with self.assertRaises(ValueError):
            rc1.validity_weights(self.defects, 0.0, self.masks)


class LossTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.delta = np.array([0.02, -0.01])
        self.policy_home = rng.normal(0, 0.01, size=(8, 2))
        self.weights = np.ones(8)

    def test_translating_policy_has_zero_consistency_loss(self):
        shifted = self.policy_home + self.delta
        loss = rc1.consistency_loss(self.policy_home, shifted, self.delta,
                                    self.weights, lam=1.0)
        self.assertAlmostEqual(loss, 0.0, places=12)

    def test_deviation_is_penalized_in_physical_units(self):
        shifted = self.policy_home + self.delta + np.array([0.01, 0.0])
        loss = rc1.consistency_loss(self.policy_home, shifted, self.delta,
                                    self.weights, lam=1.0)
        self.assertGreater(loss, 0.009)
        self.assertLess(loss, 0.011)

    def test_weighted_loss_ignores_zero_weight_pairs(self):
        deviation = np.zeros_like(self.policy_home)
        deviation[:4] = np.array([0.05, 0.0])     # defect only on the zero-weighted pairs
        shifted = self.policy_home + self.delta + deviation
        weights = self.weights.copy()
        weights[:4] = 0.0
        weighted = rc1.consistency_loss(self.policy_home, shifted, self.delta,
                                        weights, lam=1.0)
        uniform = rc1.consistency_loss(self.policy_home, shifted, self.delta,
                                       self.weights, lam=1.0)
        self.assertAlmostEqual(weighted, 0.0, places=12)
        self.assertGreater(uniform, 0.02)

    def test_chunk_outputs_and_guards(self):
        home_chunk = np.zeros((8, 4, 2))
        shifted_chunk = home_chunk + self.delta
        loss = rc1.consistency_loss(home_chunk, shifted_chunk, self.delta,
                                    self.weights, lam=0.5)
        self.assertAlmostEqual(loss, 0.0, places=12)
        with self.assertRaises(ValueError):
            rc1.consistency_loss(self.policy_home, self.policy_home, self.delta,
                                 self.weights, lam=-1.0)
        with self.assertRaises(ValueError):
            rc1.consistency_loss(self.policy_home, self.policy_home[:, :1],
                                 self.delta, self.weights, lam=1.0)


if __name__ == "__main__":
    unittest.main()
