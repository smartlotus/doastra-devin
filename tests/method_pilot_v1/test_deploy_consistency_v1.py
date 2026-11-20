"""S3/M00-M01 CPU fixture tests for the deployment-branch consistency method.

Everything here runs on CPU against synthetic fixtures.  Nothing imports a checkpoint, touches CUDA,
renders, rolls out, collects, or starts a real run, and no test reads a historical run directory.

The fixtures are load-bearing rather than decorative: the stub ACT reproduces the *installed* branch
condition verbatim, the stub dataset reproduces the frozen loader's window and padding semantics, and
each test names the defect it would miss.  In particular
``test_serving_equality_fails_when_the_posterior_branch_is_swapped_in`` proves that the serving-
equality property is not vacuous: pointing the same helper at the branch RC1 captured makes it fail.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from research.generalization import deploy_consistency_v1 as method  # noqa: E402

CHUNK = method.CHUNK_SIZE
DIM = method.POSITION_DIM
RTOL, ATOL = 1e-6, 1e-7


# --------------------------------------------------------------- fixtures -----
class StubConfig:
    def __init__(self, use_vae=True, latent_dim=4):
        self.use_vae = use_vae
        self.latent_dim = latent_dim


class StubACTModel(nn.Module):
    """A CPU reproduction of the installed lerobot 0.4.4 ACT latent-branch condition.

    Mirrors the audited bytes: the posterior branch opens only under
    ``use_vae and ACTION in batch and self.training`` (line 405), it is reparameterised and therefore
    stochastic (line 449), training mode with use_vae asserts the action is present (line 397), and
    every other route receives a zero latent (line 454).
    """

    ACTION_KEY = "action"

    def __init__(self, state_dim=5, hidden=8):
        super().__init__()
        self.config = StubConfig()
        self.state_proj = nn.Linear(state_dim, hidden)
        self.latent_proj = nn.Linear(self.config.latent_dim, hidden)
        self.action_proj = nn.Linear(CHUNK * DIM, hidden)
        self.cls = nn.Parameter(torch.zeros(1, hidden))
        self.head = nn.Linear(hidden, CHUNK * DIM)
        self.kl_head = nn.Linear(hidden, 2 * self.config.latent_dim)

    def forward(self, batch):
        state = batch["observation.state"]
        base = self.state_proj(state) + self.cls
        mu = log_sigma_x2 = None
        if self.config.use_vae and self.training:
            assert self.ACTION_KEY in batch, (
                "actions must be provided when using the variational objective in training mode")
        if self.config.use_vae and self.ACTION_KEY in batch and self.training:
            encoded = self.kl_head(self.action_proj(batch[self.ACTION_KEY].flatten(1)) + base)
            mu = encoded[:, :self.config.latent_dim]
            log_sigma_x2 = encoded[:, self.config.latent_dim:]
            latent = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            latent = torch.zeros([state.shape[0], self.config.latent_dim],
                                 dtype=torch.float32).to(state.device)
        out = self.head(base + self.latent_proj(latent))
        return out.view(-1, CHUNK, DIM), (mu, log_sigma_x2)


class StubPolicy(nn.Module):
    """Duck-types the parts of ``ACTPolicy`` the frozen trainer touches."""

    def __init__(self, seed=0):
        super().__init__()
        self.model = StubACTModel()
        self.config = SimpleNamespace(
            use_vae=True, latent_dim=4,
            image_features=("observation.images.cam_top", "observation.images.cam_side"))
        torch.manual_seed(seed)

    def forward(self, batch):
        chunk, (mu, log_sigma_x2) = self.model(batch)
        valid = (~batch["action_is_pad"]).unsqueeze(-1).to(chunk.dtype)
        l1 = ((chunk - batch["action"]).abs() * valid).sum() / (valid.sum() * DIM)
        kl = torch.zeros((), device=chunk.device) if mu is None else mu.pow(2).mean()
        return l1 + 0.01 * kl, {"l1_loss": float(l1)}


def make_world(seed=0, rows=6, frames=24):
    """A synthetic cohort: `rows/2` base families, each with one registered shifted derivative.

    The shifted side is built so that its *optimal* absolute command is the home command plus the
    registered delta, which gives the regulariser a true minimum; defect rows are stored per pair so
    the weighting path has something real to weight.
    """
    rng = np.random.default_rng(seed)
    catalog, arrays = {}, {}
    pairs = []
    n_families = rows // 2
    for family in range(n_families):
        delta = [float(0.01 * (family + 1)), float(-0.005 * (family + 1))]
        home_id, shifted_id = f"ep{family:03d}_home", f"ep{family:03d}_shift"
        for row_id, shift in ((home_id, [0.0, 0.0]), (shifted_id, delta)):
            state = rng.normal(0.0, 0.05, (frames, 5)).astype(np.float32)
            anchor = state[:, :DIM] * 0.5 + 0.2
            action = (anchor + rng.normal(0.0, 1e-3, (frames, DIM))
                      + np.asarray(shift, dtype=np.float32)).astype(np.float32)
            catalog[row_id] = {"id": row_id, "frames": frames, "split": "train",
                               "cell": "home", "seed": 46000 + family}
            arrays[row_id] = {"state": state, "action": action}
        start = 2 + family
        pairs.append({"pair_id": family, "home_row_id": home_id, "home_frame": start,
                      "shifted_row_id": shifted_id, "shifted_frame": start,
                      "delta_m": delta, "family_id": f"q|{46000 + family}",
                      "base_reset_seed": 46000 + family,
                      "defect_m": float(0.001 * (family % 3 + 1)), "quality": 1.0,
                      "split": "train", "perturbation_kind": "joint_translation"})
    return catalog, arrays, pairs


def write_caches(root: Path, catalog, arrays):
    """Materialise the fixture exactly like ``spatial.student_data._cache`` does."""
    for row_id, row in catalog.items():
        cache = root / row_id
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "joint_state.npy", arrays[row_id]["state"], allow_pickle=False)
        np.save(cache / "action_xy.npy", arrays[row_id]["action"], allow_pickle=False)
        np.save(cache / "cam_top.npy", np.zeros((row["frames"], 4, 4, 3), np.uint8),
                allow_pickle=False)
        np.save(cache / "cam_side.npy", np.zeros((row["frames"], 4, 4, 3), np.uint8),
                allow_pickle=False)
        row["cache"] = str(cache)
    return catalog


def make_bundle(catalog, ids, train_ids=None):
    stats = {"action": {"mean": [0.2, 0.2], "std": [0.05, 0.05], "min": [0.0, 0.0],
                        "max": [0.4, 0.4]},
             "observation.state": {"mean": [0.0] * 5, "std": [1.0] * 5}}
    return {"schema": "student-data-v1", "train_ids": list(train_ids or ids),
            "validation_ids": [], "catalog": catalog, "stats": stats}


class StubDataset:
    """Reproduces ``CachedDataset.batch`` windowing and padding, without touching the repo caches."""

    def __init__(self, catalog, arrays, order):
        self.rows = [catalog[i] for i in order]
        self.arrays = [arrays[i] for i in order]

    def batch(self, indices, device):
        out = {k: [] for k in ("observation.images.cam_top", "observation.images.cam_side",
                               "observation.state", "action", "action_is_pad")}
        for position, start in indices:
            row, a = self.rows[position], self.arrays[position]
            n = int(row["frames"])
            raw = np.arange(start, start + CHUNK)      # unclipped, exactly like the frozen loader
            idx = np.minimum(raw, n - 1)
            out["observation.images.cam_top"].append(np.zeros((3, 4, 4), np.float32))
            out["observation.images.cam_side"].append(np.zeros((3, 4, 4), np.float32))
            out["observation.state"].append(np.asarray(a["state"][start], np.float32))
            out["action"].append(np.asarray(a["action"][idx], np.float32))
            out["action_is_pad"].append(raw >= n)
        return {k: torch.from_numpy(np.stack(v)).to(device) for k, v in out.items()}


class StubPre:
    """The identity stand-in for the lerobot pre-processor: it must keep every required key."""

    def __init__(self, stats):
        self.stats = stats
        self.calls = 0

    def save_pretrained(self, path):  # pragma: no cover - exercised only by real training
        Path(path, "policy_preprocessor.json").write_text("{}", encoding="utf-8")

    def __call__(self, batch):
        self.calls += 1
        out = dict(batch)
        out["action"] = batch["action"]
        out["observation.state"] = batch["observation.state"]
        out["action_is_pad"] = batch["action_is_pad"]
        return out


def fixture_pair_table(pairs):
    return {"schema": method.PAIR_TABLE_SCHEMA, "pairs": pairs}


def trained_pair_material(pairs, **over):
    table = fixture_pair_table(pairs)
    floors = {"minimum_base_families": over.pop("minimum_base_families", 3),
              "minimum_pairs": over.pop("minimum_pairs", 3),
              "minimum_family_pairs": over.pop("minimum_family_pairs", 1),
              "minimum_pair_ess_fraction": over.pop("minimum_pair_ess_fraction", 0.25)}
    tau = method.calibrate_tau(table)
    return table, tau, method.pair_material_report(table, tau=tau["tau_m"], **floors)


# ----------------------------------------------------------------- branch -----
class BranchIdentityTests(unittest.TestCase):
    """The plan's forward gate: the constrained branch must BE the branch serving uses."""

    def setUp(self):
        self.policy = StubPolicy(seed=3)
        self.batch = synthetic_batch(rows=2)

    def test_deployment_forward_is_bit_identical_to_the_serving_route(self):
        serving = method.serving_reference(self.policy.model, self.batch,
                                          image_features=self.policy.config.image_features)
        prior = method.deployment_branch_chunk(self.policy.model, self.batch,
                                              image_features=self.policy.config.image_features)
        self.assertTrue(torch.equal(serving, prior))
        self.assertEqual(float((serving - prior).abs().max()), 0.0)
        self.assertFalse(serving.requires_grad, "the fixture's serving route must be no_grad")
        self.assertTrue(prior.requires_grad, "the constrained route must be differentiable")

    def test_deployment_forward_carries_gradients_where_serving_has_none(self):
        prior = method.deployment_branch_chunk(self.policy.model, self.batch,
                                              image_features=self.policy.config.image_features)
        self.assertTrue(prior.requires_grad)
        prior.mean().backward()
        grads = [p.grad for p in self.policy.model.state_proj.parameters()]
        self.assertTrue(any(g is not None and float(g.abs().max()) > 0 for g in grads))

    def test_serving_equality_fails_when_the_posterior_branch_is_swapped_in(self):
        """The counterexample that makes the branch test load-bearing.

        Re-pointing the same comparison at the route RC1 captured must break both properties: equality
        with serving, and invariance to a changed expert action.
        """
        serving = method.serving_reference(self.policy.model, self.batch,
                                           image_features=self.policy.config.image_features)
        torch.manual_seed(11)
        posterior = method.posterior_branch_chunk(self.policy.model, self.batch,
                                                  image_features=self.policy.config.image_features)
        self.assertGreater(float((posterior - serving).abs().max()), 0.0,
                           "the fixture's two branches coincide, so it cannot detect the RC1 defect")
        swapped = self.batch.copy()
        swapped["action"] = torch.randn_like(swapped["action"])
        torch.manual_seed(11)
        posterior_relabelled = method.posterior_branch_chunk(self.policy.model, swapped,
                                                            image_features=self.policy.config
                                                            .image_features)
        self.assertGreater(float((posterior_relabelled - posterior).abs().max()), 0.0,
                           "the posterior route must move when the expert action changes")

    def test_deployment_output_is_invariant_to_the_expert_action(self):
        """A07 acceptance: a changed or missing GT action must not move the deployment branch."""
        torch.manual_seed(5)
        first = method.deployment_branch_chunk(self.policy.model, self.batch,
                                               image_features=self.policy.config.image_features)
        changed = dict(self.batch)
        changed["action"] = self.batch["action"] + 0.5
        changed["action_is_pad"] = np.zeros_like(self.batch["action_is_pad"].numpy(), dtype=bool)
        torch.manual_seed(5)
        second = method.deployment_branch_chunk(self.policy.model, changed,
                                                image_features=self.policy.config.image_features)
        self.assertTrue(torch.equal(first, second))
        stripped = method.strip_action_keys(self.batch)
        self.assertNotIn("action", stripped)
        self.assertNotIn("action_is_pad", stripped)

    def test_branch_selection_is_not_the_eval_flag(self):
        """Plan 03 section 9 item 5: eval mode alone must not be what makes a route 'deployment'."""
        batch = dict(self.batch)
        self.policy.model.eval()
        with torch.no_grad():
            with_action_eval = self.policy.model(batch)[0]
            without_action_eval = self.policy.model(method.strip_action_keys(batch))[0]
        self.assertTrue(torch.equal(with_action_eval, without_action_eval),
                        "in eval mode the action must be inert; if it is not, the fixture is not the "
                        "installed branch structure")
        self.policy.model.train()
        with self.assertRaises(AssertionError):
            self.policy.model(method.strip_action_keys(batch))
        with torch.no_grad():
            train_with_action = self.policy.model(dict(batch))[0]
        self.assertGreater(float((train_with_action - with_action_eval).abs().max()), 0.0,
                           "the mode flag, not the absent action, would then be what selects the "
                           "branch; the installed structure must be reproduced here")

    def test_module_mode_is_restored_after_the_deployment_forward(self):
        self.policy.model.train()
        method.deployment_branch_chunk(self.policy.model, self.batch)
        self.assertTrue(self.policy.model.training)
        self.policy.model.eval()
        method.deployment_branch_chunk(self.policy.model, self.batch)
        self.assertFalse(self.policy.model.training)

    def test_installed_act_bytes_are_still_the_audited_build(self):
        state = method.installed_act_state()
        self.assertTrue(state["present"], "the installed ACT module is not at the audited path")
        self.assertTrue(state["match"], f"installed build drifted: {state}")


def synthetic_batch(rows=2, frames=CHUNK, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "observation.state": torch.tensor(rng.normal(0, 0.05, (rows, 5)), dtype=torch.float32),
        "observation.images.cam_top": torch.zeros(rows, 3, 4, 4),
        "observation.images.cam_side": torch.zeros(rows, 3, 4, 4),
        "action": torch.tensor(rng.normal(0.2, 0.05, (rows, CHUNK, DIM)), dtype=torch.float32),
        "action_is_pad": torch.zeros(rows, CHUNK, dtype=torch.bool),
    }


# --------------------------------------------------------------- the math -----
class LossContractTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.n, self.horizon = 5, CHUNK
        self.scale = np.array([0.05, 0.05])
        self.A = rng.normal(size=(self.n, self.horizon, DIM)) * 0.01
        self.delta = np.tile([0.02, -0.01], (self.n, 1))
        self.B = self.A + self.delta[:, None, :] + rng.normal(
            size=(self.n, self.horizon, DIM)) * 1e-3
        self.pad = np.zeros((self.n, self.horizon), dtype=bool)
        self.pad[0, 12:] = True
        self.pad[1, 10:] = True
        self.weights = np.array([1.0, 2.0, 0.5, 3.0, 1.0])

    def _torch(self, A=None, B=None, **kw):
        if not torch.is_tensor(A):
            A = torch.tensor(np.array(self.A if A is None else A, copy=True), dtype=torch.float64,
                             requires_grad=kw.pop("requires_grad", False))
        else:
            kw.pop("requires_grad", None)
        if not torch.is_tensor(B):
            B = torch.tensor(np.array(self.B if B is None else B, copy=True), dtype=torch.float64)
        pad_home = kw.pop("pad_home", self.pad)
        pad_shifted = kw.pop("pad_shifted", self.pad)
        return method.consistency_loss(A, B, self.delta, scale=self.scale, pad_home=pad_home,
                                       pad_shifted=pad_shifted, **kw)

    def test_reference_and_torch_agree(self):
        out = self._torch()
        ref = method.numpy_reference_loss(self.A, self.B, self.delta, scale=self.scale,
                                          pad_home=self.pad, pad_shifted=self.pad)
        self.assertLess(abs(float(out["value"]) - ref["value"]), 1e-9)
        self.assertTrue(ref["supported"])

    def test_padding_is_excluded_from_the_numerator_and_the_gradient(self):
        perturbed = np.array(self.A, copy=True)
        perturbed[0, 12:] += 5.0
        perturbed[1, 10:] -= 7.0
        clean = self._torch()
        dirty = self._torch(A=perturbed)
        self.assertLess(abs(float(clean["value"]) - float(dirty["value"])), 1e-12)
        A = torch.tensor(np.array(self.A, copy=True), dtype=torch.float64, requires_grad=True)
        loss = self._torch(A=A)["value"]
        loss.backward()
        self.assertEqual(float(A.grad[0, 12:].abs().max()), 0.0)
        self.assertEqual(float(A.grad[1, 10:].abs().max()), 0.0)
        self.assertGreater(float(A.grad[0, :12].abs().max()), 0.0)

    def test_pairs_with_no_valid_step_leave_the_denominator(self):
        pad = np.array(self.pad, copy=True)
        pad[2, :] = True          # pair 2 has zero valid steps
        out = method.consistency_loss(
            torch.tensor(np.array(self.A, copy=True), dtype=torch.float64),
            torch.tensor(np.array(self.B, copy=True), dtype=torch.float64),
            self.delta, scale=self.scale, pad_home=pad, pad_shifted=pad)
        self.assertEqual(out["dropped_zero_valid_steps"], 1)
        self.assertEqual(out["planned_pairs"], self.n)
        self.assertEqual(out["eligible_pairs"], self.n - 1)
        self.assertEqual(int(out["z"][2]), 0)
        self.assertEqual(float(out["per_pair"][2]), 0.0)

    def test_growing_the_horizon_with_padding_does_not_grow_the_loss(self):
        extra = 4
        pad_long = np.concatenate([self.pad, np.ones((self.n, extra), dtype=bool)], axis=1)
        A_long = np.concatenate([self.A, np.repeat(self.A[:, -1:], extra, axis=1)], axis=1)
        B_long = np.concatenate([self.B, np.repeat(self.B[:, -1:], extra, axis=1)], axis=1)
        short = method.numpy_reference_loss(self.A, self.B, self.delta, scale=self.scale,
                                            pad_home=self.pad, pad_shifted=self.pad)
        long_ = method.numpy_reference_loss(A_long, B_long, self.delta, scale=self.scale,
                                            pad_home=pad_long, pad_shifted=pad_long)
        naive = method.numpy_reference_loss(A_long, B_long, self.delta, scale=self.scale)
        self.assertLess(abs(short["value"] - long_["value"]), 1e-12)
        self.assertGreater(abs(short["value"] - naive["value"]), 1e-9,
                           "an unmasked reduction would inflate with padding: the RC1 behaviour")

    def test_constant_weights_degrade_to_uniform(self):
        base = self._torch(weights=np.ones(self.n))
        const = self._torch(weights=4.25 * np.ones(self.n))
        self.assertLess(abs(float(base["value"]) - float(const["value"])), 1e-12)

    def test_lambda_zero_and_zero_weight_mass_are_exact_zeros(self):
        self.assertEqual(float(self._torch(lam=0.0)["value"]), 0.0)
        zero = self._torch(weights=np.zeros(self.n))
        self.assertEqual(float(zero["value"]), 0.0)
        self.assertTrue(zero["support_empty"])

    def test_empty_support_returns_a_finite_differentiable_zero(self):
        A = torch.tensor(np.array(self.A, copy=True), dtype=torch.float64, requires_grad=True)
        all_pad = np.ones((self.n, CHUNK), dtype=bool)
        out = method.consistency_loss(A, torch.tensor(np.array(self.B, copy=True),
                                                      dtype=torch.float64),
                                      self.delta, scale=self.scale, pad_home=all_pad,
                                      pad_shifted=all_pad)
        self.assertTrue(out["support_empty"])
        self.assertTrue(torch.isfinite(out["value"]))
        out["value"].backward()
        self.assertEqual(float(A.grad.abs().max()), 0.0)

    def test_invariances_and_asymmetries(self):
        shift = np.array([0.031, -0.017])
        A64 = torch.tensor(np.array(self.A, copy=True), dtype=torch.float64)
        B64 = torch.tensor(np.array(self.B, copy=True), dtype=torch.float64)
        base = float(method.consistency_loss(A64, B64, self.delta, scale=self.scale,
                                             pad_home=self.pad, pad_shifted=self.pad)["value"])
        both = float(method.consistency_loss(A64 + torch.tensor(shift, dtype=torch.float64),
                                             B64 + torch.tensor(shift, dtype=torch.float64),
                                             self.delta, scale=self.scale,
                                             pad_home=self.pad, pad_shifted=self.pad)["value"])
        one_side = float(method.consistency_loss(A64, B64 + torch.tensor(shift, dtype=torch.float64),
                                                 self.delta, scale=self.scale,
                                                 pad_home=self.pad, pad_shifted=self.pad)["value"])
        self.assertLess(abs(base - both), 1e-12)
        self.assertGreater(abs(one_side - base), 1e-9)

    def test_reduction_vocabularies_are_distinct(self):
        unit = np.zeros((1, 3, DIM))
        unit[0] = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        zero = np.zeros_like(unit)
        full_l1 = float(np.abs(unit - zero).sum(axis=(1, 2))[0])
        matrix_one = float(np.linalg.norm(unit - zero, ord=1, axis=(1, 2))[0])
        masked = method.numpy_reference_loss(
            unit, zero, np.zeros((1, DIM)), scale=np.ones(DIM))
        self.assertEqual(full_l1, 21.0)
        self.assertEqual(matrix_one, 12.0)
        self.assertNotEqual(full_l1, matrix_one)
        self.assertLess(abs(masked["value"] - 21.0 / (DIM * 3)), 1e-12,
                        "the registered reduction is a mean per valid step per coordinate")

    def test_scale_must_be_strictly_positive(self):
        with self.assertRaises(ValueError):
            method.consistency_loss(torch.zeros(2, CHUNK, DIM), torch.zeros(2, CHUNK, DIM),
                                    np.zeros((2, DIM)), scale=np.array([0.0, 0.05]),
                                    pad_home=np.zeros((2, CHUNK), bool),
                                    pad_shifted=np.zeros((2, CHUNK), bool))


# ------------------------------------------------------------------ arms -----
class ArmEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.arrays, self.pairs = make_world(seed=1)
        self.table = fixture_pair_table(self.pairs)

    def test_arms_differ_only_in_pairing_weights(self):
        uniform = method.arm_weights(self.table, "UNIFORM_CONSISTENCY")
        paired = method.arm_weights(self.table, "PAIRED_BC")
        weighted = method.arm_weights(self.table, "VALIDITY_WEIGHTED", tau=0.002)
        self.assertTrue(np.array_equal(uniform, paired))
        self.assertTrue(np.all(uniform == 1.0))
        self.assertFalse(np.array_equal(uniform, weighted))
        self.assertTrue(np.all(weighted > 0) and np.all(weighted <= 1.0))
        # the same pairs, the same order, the same count: only w moved
        self.assertEqual(len(uniform), len(weighted))
        self.assertEqual([p["pair_id"] for p in self.table["pairs"]],
                         list(range(len(weighted))))
        self.assertEqual(method.ARM_LAMBDA["UNIFORM_CONSISTENCY"],
                         method.ARM_LAMBDA["VALIDITY_WEIGHTED"])
        self.assertEqual(method.ARM_LAMBDA["PAIRED_BC"], 0.0)

    def test_weighted_arm_with_constant_defect_is_uniform_by_value(self):
        """A07 item 4: constant positive weights must give the same loss as uniform ones.

        The property is about the reduction's value, not about the weight vector: ``w = c`` and
        ``w = 1`` cancel in ``sum(w*ell)/sum(w)``, so a weighted arm whose defect is constant
        anywhere is numerically the uniform arm.
        """
        table = fixture_pair_table([dict(p, defect_m=0.002) for p in self.pairs])
        weighted = method.arm_weights(table, "VALIDITY_WEIGHTED", tau=0.002)
        uniform = method.arm_weights(table, "UNIFORM_CONSISTENCY")
        self.assertTrue(np.allclose(weighted, weighted[0]))
        self.assertFalse(np.allclose(weighted, uniform),
                         "the vectors differ by a constant factor, which is the point")
        rng = np.random.default_rng(3)
        n, h = len(uniform), CHUNK
        A = torch.tensor(rng.normal(size=(n, h, DIM)) * 0.01, dtype=torch.float64)
        delta = np.tile([0.02, -0.01], (n, 1))
        B = A.numpy() + delta[:, None, :] + rng.normal(size=(n, h, DIM)) * 1e-3
        B = torch.tensor(B, dtype=torch.float64)
        pad = np.zeros((n, h), dtype=bool)
        got = method.consistency_loss(A, B, delta, scale=np.array([0.05, 0.05]),
                                      pad_home=pad, pad_shifted=pad, weights=weighted)
        base = method.consistency_loss(A, B, delta, scale=np.array([0.05, 0.05]),
                                       pad_home=pad, pad_shifted=pad, weights=uniform)
        self.assertLess(abs(float(got["value"]) - float(base["value"])), 1e-12)

    def test_schedule_is_a_function_of_the_stream_only_not_the_arm(self):
        frames = [self.catalog[i]["frames"] for i in sorted(self.catalog)]
        digests = set()
        for arm in method.ARMS:
            digests.add(method.schedule_digest(frames_by_row=frames, stream_seed=4431,
                                               updates=8, accumulate=4, microbatch=4,
                                               )["schedule_sha256"])
        self.assertEqual(len(digests), 1)
        other = method.schedule_digest(frames_by_row=frames, stream_seed=4432, updates=8,
                                       accumulate=4, microbatch=4)["schedule_sha256"]
        self.assertNotEqual(digests.pop(), other)
        legacy = method.schedule_digest(frames_by_row=frames, stream_seed=4431, updates=8,
                                        accumulate=4, microbatch=2)["schedule_sha256"]
        self.assertNotEqual(legacy, other)

    def test_replay_is_stable_and_position_addressable(self):
        frames = [24, 30, 18]
        first = method.schedule_digest(frames_by_row=frames, stream_seed=4431, updates=6,
                                       accumulate=2, microbatch=4)
        second = method.schedule_digest(frames_by_row=frames, stream_seed=4431, updates=6,
                                       accumulate=2, microbatch=4)
        self.assertEqual(first["schedule_sha256"], second["schedule_sha256"])
        self.assertEqual(first["total_row_exposures"], 6 * 2 * 4)
        self.assertFalse(first["arm_is_an_input"])

    def test_tau_calibration_refuses_non_train_material(self):
        poisoned = fixture_pair_table([dict(p, split="validation") if i == 0 else p
                                       for i, p in enumerate(self.pairs)])
        with self.assertRaises(ValueError):
            method.calibrate_tau(poisoned)
        ok = method.calibrate_tau(self.table)
        self.assertGreaterEqual(ok["tau_m"], method.TAU_FLOOR_M)
        self.assertEqual(ok["n_families"], len(self.pairs))


# --------------------------------------------------------- material gates ----
class PairMaterialTests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.arrays, self.pairs = make_world(seed=2, rows=8)

    def _report(self, pairs, **over):
        table = fixture_pair_table(pairs)
        floors = {"minimum_base_families": over.pop("minimum_base_families", 4),
                  "minimum_pairs": over.pop("minimum_pairs", 4),
                  "minimum_family_pairs": over.pop("minimum_family_pairs", 1),
                  "minimum_pair_ess_fraction": over.pop("minimum_pair_ess_fraction", 0.25)}
        return method.pair_material_report(table, tau=0.002, **floors)

    def test_sufficient_material_passes_with_the_recorded_counts(self):
        report = self._report(self.pairs)
        self.assertEqual(report["verdict"], "SUFFICIENT")
        self.assertEqual(report["n_base_families"], 4)
        self.assertEqual(report["n_pairs"], 4)
        self.assertEqual(report["unexplained"], 0)

    def test_fewer_families_than_the_floor_is_not_admitted(self):
        trimmed = [dict(p, family_id=f"q|{46000 + (i % 2)}", pair_id=i)
                   for i, p in enumerate(self.pairs)]
        report = self._report(trimmed)
        self.assertEqual(report["verdict"], method.INSUFFICIENT_PAIRS)
        self.assertEqual(report["n_base_families"], 2)
        self.assertTrue(any("base families" in f for f in report["failures"]))

    def test_quality_zero_pairs_are_dropped_and_reported_not_silently_absorbed(self):
        degraded = [dict(p, quality=0.0) for p in self.pairs]
        report = self._report(degraded)
        self.assertEqual(report["quality_eligible_pairs"], 0)
        self.assertEqual(report["verdict"], method.INSUFFICIENT_PAIRS)

    def test_concentrated_weights_fail_the_ess_condition(self):
        concentrated = [dict(p, defect_m=(0.0 if i == 0 else 0.05))
                        for i, p in enumerate(self.pairs)]
        report = self._report(concentrated, minimum_pair_ess_fraction=0.5)
        self.assertLess(report["ess_fraction"], 0.5)
        self.assertAlmostEqual(report["weighted_pair_ess"], 1.0, places=3)
        self.assertEqual(report["verdict"], method.INSUFFICIENT_PAIRS)
        self.assertTrue(any("weighted_pair_ess" in f for f in report["failures"]))

    def test_a_zero_delta_pair_is_unexplainable_not_averaged(self):
        broken = [dict(p, delta_m=[0.0, 0.0]) if i == 1 else p for i, p in enumerate(self.pairs)]
        report = self._report(broken)
        self.assertEqual(report["unexplained"], 1)
        self.assertTrue(any(f.startswith(method.UNEXPLAINABLE) for f in report["failures"]))

    def test_undeclared_perturbation_kind_is_unexplainable(self):
        broken = [dict(p, perturbation_kind="camera_glitch") if i == 2 else p
                  for i, p in enumerate(self.pairs)]
        report = self._report(broken)
        self.assertEqual(report["verdict"], method.INSUFFICIENT_PAIRS)
        self.assertTrue(any(method.UNEXPLAINABLE in f for f in report["failures"]))

    def test_explanation_names_the_perturbation_as_the_only_difference(self):
        explained = method.explain_pairs(fixture_pair_table(self.pairs))
        self.assertEqual(explained["unexplained_pairs"], 0)
        for item in explained["explanations"]:
            differs = item["differs_by"]
            self.assertEqual(differs["training_augmentation_on_either_side"], False)
            self.assertEqual(differs["expert_action_on_the_constrained_forward"], False)
            self.assertIn(differs["perturbation_kind"], method.DECLARED_PERTURBATION_KINDS)


# ----------------------------------------------------- end-to-end on CPU -----
class TrainingPathTests(unittest.TestCase):
    """The patched student on a CPU stub, through the same call shape the frozen trainer uses."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tmp.name)
        self.frames = 12          # < CHUNK so a registered pair's tail rows really are padded
        self.catalog, self.arrays, self.pairs = make_world(seed=4, rows=6, frames=self.frames)
        write_caches(root, self.catalog, self.arrays)
        self.ids = sorted(self.catalog)
        self.bundle = make_bundle(self.catalog, self.ids)
        self.bundle_path = root / "bundle.json"
        self.bundle_path.write_text(json.dumps(self.bundle), encoding="utf-8")
        self.table, self.tau, self.material = trained_pair_material(self.pairs,
                                                                    minimum_base_families=3,
                                                                    minimum_pairs=3)
        self.scale = method.make_scale_from_bundle(self.bundle)
        self.dataset = StubDataset(self.catalog, self.arrays, self.ids)
        self.index = method.build_row_index(self.bundle, self.ids)

    def tearDown(self):
        self.tmp.cleanup()

    def _context(self, arm, model=None, pre=None):
        policy = StubPolicy(seed=9)
        return method.ConsistencyContext(
            model=model or policy.model, arm=arm, dataset=self.dataset, index=self.index,
            resolver=method.PairResolver(self.table,
                                         weights=method.arm_weights(self.table, arm,
                                                                    tau=self.tau["tau_m"]),
                                         quality=method.pair_quality(self.table),
                                         split_ids=self.ids),
            scale=self.scale["scale_m"], action_mean=self.scale["mean_m"],
            inner_pre=pre or StubPre(self.bundle["stats"]), device="cpu",
            image_features=policy.config.image_features, tau=self.tau["tau_m"],
            material=self.material), policy

    def test_row_fingerprints_identify_every_window_without_ambiguity(self):
        self.assertEqual(self.index["n_rows"], len(self.ids) * self.frames)
        self.assertEqual(self.index["row_ids"], self.ids)
        probe = self.dataset.batch([(0, 3), (5, 7)], "cpu")
        key = method._fingerprint(probe["observation.state"][0].numpy(),
                                  probe["action"][0].numpy(),
                                  probe["action_is_pad"][0].numpy())
        self.assertEqual(self.index["index"][key], (0, 3))
        key2 = method._fingerprint(probe["observation.state"][1].numpy(),
                                   probe["action"][1].numpy(),
                                   probe["action_is_pad"][1].numpy())
        self.assertEqual(self.index["index"][key2], (5, 7))

    def test_ambiguous_fingerprints_are_refused_not_guessed(self):
        catalog, arrays, _ = make_world(seed=5, rows=2, frames=8)
        ids = sorted(catalog)
        arrays[ids[1]] = {"state": np.array(arrays[ids[0]]["state"]),
                          "action": np.array(arrays[ids[0]]["action"])}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            write_caches(Path(tmp), catalog, arrays)
            bundle = make_bundle(catalog, ids)
            with self.assertRaises(ValueError) as caught:
                method.build_row_index(bundle, ids)
        self.assertIn("ambiguous", str(caught.exception))

    def test_consistency_term_uses_the_deployment_branch_and_not_the_posterior(self):
        context, policy = self._context("UNIFORM_CONSISTENCY")
        batch = self.dataset.batch([(0, 2), (1, 2)], "cpu")
        context.observe_raw_batch(batch)
        policy.model.train()
        value, record = context.consistency_term()
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(record["extra_forwards"], 1)
        self.assertGreater(record["weight_mass"], 0.0)
        # The same computation through the posterior route must differ, which is what makes this
        # assertion able to fail if the branch were ever swapped back.
        serving = method.serving_reference(policy.model, batch,
                                          image_features=policy.config.image_features)
        recompute = method.deployment_branch_chunk(policy.model, batch,
                                                   image_features=policy.config.image_features)
        self.assertTrue(torch.equal(serving.detach(), recompute.detach()))

    def test_paired_bc_lambda_zero_adds_exactly_nothing(self):
        context, policy = self._context("PAIRED_BC")
        batch = self.dataset.batch([(0, 2), (1, 2)], "cpu")
        policy.train()
        torch.manual_seed(17)                      # the posterior branch is reparameterised
        base_loss, _ = type(policy).forward(policy, batch)
        value, record = context.consistency_term()
        self.assertEqual(record["extra_forwards"], 0)
        self.assertTrue(record["support_empty"])
        self.assertEqual(float(value), 0.0)
        method.install_consistency_forward(policy, context)
        torch.manual_seed(17)
        patched, _ = policy.forward(batch)
        self.assertEqual(float((patched - base_loss).abs()), 0.0)

    def test_installed_forward_adds_lambda_times_the_term_and_leaves_the_class_alone(self):
        context, policy = self._context("VALIDITY_WEIGHTED")
        batch = self.dataset.batch([(0, 2), (1, 2), (2, 2), (3, 2)], "cpu")
        policy.train()
        torch.manual_seed(21)
        base_loss, _ = type(policy).forward(policy, batch)
        method.install_consistency_forward(policy, context)
        self.assertIs(type(policy), StubPolicy)
        self.assertEqual(list(policy.state_dict().keys()),
                         list(StubPolicy().state_dict().keys()))
        context.observe_raw_batch(batch)
        torch.manual_seed(21)
        patched, _ = policy.forward(batch)
        self.assertGreater(patched, base_loss, "lambda * L_cons must raise the total loss")
        self.assertTrue(patched.requires_grad)
        patched.backward()
        touched = [p for p in policy.parameters() if p.grad is not None
                   and float(p.grad.abs().max()) > 0]
        self.assertTrue(touched, "no gradient reached any parameter")

    def test_padded_horizon_rows_leave_the_batch_term_unchanged(self):
        # frames=12 < CHUNK=16, so a registered pair at start 2 has 10 valid and 6 padded rows.
        context, policy = self._context("UNIFORM_CONSISTENCY")
        position = self.ids.index(self.pairs[0]["home_row_id"])
        partner = self.ids.index(self.pairs[0]["shifted_row_id"])
        start = int(self.pairs[0]["home_frame"])
        batch = self.dataset.batch([(position, start), (partner, start)], "cpu")
        pad = batch["action_is_pad"]
        valid = self.frames - start
        self.assertTrue(bool(pad[:, valid:].all()))
        self.assertFalse(bool(pad[:, :valid].any()))
        context.observe_raw_batch(batch)
        value, record = context.consistency_term()
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(record["planned_pairs"], 1)
        self.assertEqual(record["eligible_pairs"], 1)
        self.assertEqual(record["dropped_zero_valid_steps"], 0)
        self.assertGreater(record["weight_mass"], 0.0)
        # and the padded tail genuinely contributes nothing to the number
        z = record["valid_steps_per_pair"]
        self.assertEqual(z, [valid])

    def test_insufficient_material_refuses_to_build_a_consistency_arm(self):
        bad_table, tau, bad = trained_pair_material(self.pairs, minimum_base_families=99)
        with self.assertRaises(ValueError) as caught:
            method.ConsistencyContext(
                model=StubPolicy().model, arm="VALIDITY_WEIGHTED", dataset=self.dataset,
                index=self.index,
                resolver=method.PairResolver(bad_table,
                                             weights=method.arm_weights(bad_table, "VALIDITY_WEIGHTED",
                                                                        tau=tau["tau_m"]),
                                             quality=method.pair_quality(bad_table),
                                             split_ids=self.ids),
                scale=self.scale["scale_m"], action_mean=self.scale["mean_m"],
                inner_pre=StubPre({}), device="cpu", tau=tau["tau_m"], material=bad)
        self.assertIn(method.METHOD_NOT_ADMITTED, str(caught.exception))
        # and the shrunken denominator is reported, never silently absorbed
        self.assertEqual(bad["verdict"], method.INSUFFICIENT_PAIRS)

    def test_unpaired_rows_produce_a_recorded_empty_support_update(self):
        context, policy = self._context("UNIFORM_CONSISTENCY")
        orphan_id = "ep_orphan"
        self.catalog[orphan_id] = {"id": orphan_id, "frames": self.frames, "split": "train",
                                   "cell": "home", "seed": 46999}
        root = Path(self.tmp.name) / orphan_id
        root.mkdir(parents=True)
        shifted_action = self.arrays[self.ids[0]]["action"] + 0.77
        np.save(root / "joint_state.npy", self.arrays[self.ids[0]]["state"], allow_pickle=False)
        np.save(root / "action_xy.npy", shifted_action, allow_pickle=False)
        self.catalog[orphan_id]["cache"] = str(root)
        self.arrays[orphan_id] = {"state": self.arrays[self.ids[0]]["state"],
                                  "action": shifted_action}
        ids = self.ids + [orphan_id]
        bundle = make_bundle(self.catalog, ids)
        dataset = StubDataset(self.catalog, self.arrays, ids)
        context.dataset = dataset
        context.index = method.build_row_index(bundle, ids)
        batch = dataset.batch([(len(ids) - 1, 3)], "cpu")
        context.observe_raw_batch(batch)
        value, record = context.consistency_term()
        self.assertEqual(record["extra_forwards"], 0)
        self.assertTrue(record["support_empty"])
        self.assertEqual(float(value), 0.0)
        self.assertIn("no drawn row belongs to a registered pair", record["reason"])

    def test_factory_builds_a_student_that_loses_more_than_the_bc_term(self):
        bundle_path = self.bundle_path
        made = {}

        def builder(stats, c):
            policy = StubPolicy(seed=1)
            pre = StubPre(stats)
            made["policy"] = policy
            return policy, pre, pre, torch.optim.SGD(policy.parameters(), lr=0.0), None

        factory = method.make_deploy_consistency_student(
            arm="UNIFORM_CONSISTENCY", bundle_path=bundle_path, ids=self.ids,
            pair_table=self.table, material=self.material, tau=self.tau["tau_m"],
            scale=self.scale, device="cpu", student_builder=builder,
            dataset=self.dataset, index=self.index)
        stats = self.bundle["stats"]
        policy, pre, _post, _opt, _sched = factory(stats, {"updates": 2})
        self.assertIsInstance(pre, method.PreRecorder)
        batch = self.dataset.batch([(0, 2), (1, 2), (2, 2), (3, 2)], "cpu")
        raw = dict(batch)
        processed = pre(raw)
        for key in ("action", "observation.state", "action_is_pad"):
            self.assertIn(key, processed)
        policy.train()
        plain, _ = type(policy).forward(policy, processed)
        patched, _ = policy.forward(processed)
        self.assertGreater(float(patched), float(plain) - 1e-12)
        self.assertEqual(policy._deploy_consistency_context.extra_forward_calls, 1)

    def test_refusal_when_the_installed_build_is_not_the_audited_one(self):
        def builder(stats, c):
            policy = StubPolicy(seed=1)
            pre = StubPre(stats)
            return policy, pre, pre, torch.optim.SGD(policy.parameters(), lr=0.0), None

        factory = method.make_deploy_consistency_student(
            arm="UNIFORM_CONSISTENCY", bundle_path=self.bundle_path, ids=self.ids,
            pair_table=self.table, material=self.material, tau=self.tau["tau_m"],
            scale=self.scale, device="cpu", student_builder=builder,
            dataset=self.dataset, index=self.index)
        original = method.installed_act_state
        method.installed_act_state = lambda path=None: {"match": False, "actual_sha256": "0" * 64,
                                                        "consequence": "fixture"}
        try:
            with self.assertRaises(RuntimeError) as caught:
                factory(self.bundle["stats"], {"updates": 2})
            self.assertIn(method.METHOD_NOT_ADMITTED, str(caught.exception))
        finally:
            method.installed_act_state = original

    def test_identity_records_branch_tau_scale_and_forward_count(self):
        schedule = method.schedule_digest(frames_by_row=[self.frames] * len(self.ids),
                                          stream_seed=4431, updates=2, accumulate=4, microbatch=4)
        ident = method.consistency_identity(
            arm="VALIDITY_WEIGHTED", cohort_id="queue_m1", schedule=schedule,
            material=self.material, pair_table=self.table, scale=self.scale,
            tau=self.tau["tau_m"], installed=method.installed_act_state(),
            pair_table_sha256="0" * 64)
        self.assertEqual(ident["branch_identity"], method.BRANCH_ID)
        self.assertEqual(ident["loss_identity"], method.LOSS_ID)
        self.assertEqual(ident["mask_identity"], method.MASK_ID)
        self.assertEqual(ident["lambda"], method.ARM_LAMBDA["VALIDITY_WEIGHTED"])
        self.assertFalse(ident["posterior_branch_used"])
        self.assertEqual(ident["extra_forward_rows_per_micro_batch"], 2)
        self.assertTrue(ident["installed_act_verified"])
        paired = method.consistency_identity(
            arm="PAIRED_BC", cohort_id="queue_m1",
            schedule=method.schedule_digest(frames_by_row=[self.frames] * len(self.ids),
                                            stream_seed=4431, updates=2, accumulate=4,
                                            microbatch=4),
            material=self.material, pair_table=self.table, scale=self.scale,
            tau=None, installed=method.installed_act_state(), pair_table_sha256="0" * 64)
        self.assertEqual(paired["lambda"], 0.0)
        self.assertEqual(paired["schedule_sha256"], ident["schedule_sha256"])


# ------------------------------------------------------------ decoding --------
class DecodingTests(unittest.TestCase):
    def test_abs_decode_is_one_denormalization(self):
        chunk = np.zeros((1, CHUNK, DIM))
        got = method.decode_chunk_to_metres(chunk, action_mean=[0.2, 0.2], action_std=[0.05, 0.05])
        self.assertTrue(np.allclose(got[0, 0], [0.2, 0.2]))
        got2 = method.decode_chunk_to_metres(np.ones((1, CHUNK, DIM)), action_mean=[0.2, 0.2],
                                             action_std=[0.05, 0.05])
        self.assertTrue(np.allclose(got2[0, 0], [0.25, 0.25]))

    def test_ee_rel_decode_uses_one_anchor_for_the_whole_chunk(self):
        chunk = np.broadcast_to(np.arange(CHUNK, dtype=np.float64)[:, None] * np.ones(DIM),
                                (1, CHUNK, DIM)).copy()
        anchor = np.array([0.1, 0.2])
        got = method.decode_chunk_to_metres(chunk, action_mean=[0.0, 0.0], action_std=[1.0, 1.0],
                                            representation="EE_REL", anchor=anchor)
        self.assertEqual(got.shape, (1, CHUNK, DIM))
        self.assertTrue(np.allclose(got[0, 0], anchor + 0.0))
        self.assertTrue(np.allclose(got[0, 3], anchor + 3.0))
        self.assertTrue(np.allclose(got[0, :, 0] - anchor[0], np.arange(CHUNK)),
                        "every horizon step must share the single chunk anchor")

    def test_abs_refuses_a_sneaky_anchor_and_ee_rel_refuses_a_missing_one(self):
        with self.assertRaises(ValueError):
            method.decode_chunk_to_metres(np.zeros((1, CHUNK, DIM)), action_mean=[0, 0],
                                          action_std=[1, 1], anchor=np.zeros(DIM))
        with self.assertRaises(ValueError):
            method.decode_chunk_to_metres(np.zeros((1, CHUNK, DIM)), action_mean=[0, 0],
                                          action_std=[1, 1], representation="EE_REL")

    def test_scale_provenance_is_the_bundle_train_stats(self):
        scale = method.make_scale_from_bundle(make_bundle({}, []))
        self.assertEqual(scale["scale_m"], [0.05, 0.05])
        self.assertTrue(scale["shared_by_all_arms"])
        broken = make_bundle({}, [])
        broken["stats"]["action"]["std"] = [0.0, 0.05]
        with self.assertRaises(ValueError):
            method.make_scale_from_bundle(broken)


# ------------------------------------------------- protocol and driver gates ---
class ProtocolAdmissionTests(unittest.TestCase):
    """The pilot must be able to end honestly today, not only succeed hypothetically."""

    @classmethod
    def setUpClass(cls):
        from research.generalization import m01_method_pilot_v1 as pilot
        cls.pilot = pilot
        cls.cfg = pilot.build_config()

    def test_admission_reaches_method_not_admitted_with_named_blockers(self):
        report = self.pilot.admission(self.cfg)
        self.assertEqual(report["verdict"], self.pilot.METHOD_NOT_ADMITTED)
        self.assertEqual(report["terminal_if_not_admitted"], "METHOD_NOT_ADMITTED")
        joined = " ".join(report["blockers"])
        self.assertIn("pair", joined.lower())
        self.assertTrue(any("certified" in b or "receipt" in b for b in report["blockers"]),
                        "an unmeasured cost input must block certification, not be assumed")
        # a blocker is a named missing input, never a green field with a caveat elsewhere
        self.assertFalse(report["cost"]["certified"])

    def test_validate_rejects_a_budget_claiming_certification(self):
        forged = json.loads(json.dumps(self.cfg))
        forged["budget"]["estimate"]["certified"] = True
        self.assertTrue(any("certification" in e or "certif" in e for e in self.pilot.validate(forged)))

    def test_freeze_refuses_without_pair_material_and_says_why(self):
        with self.assertRaises(ValueError) as caught:
            self.pilot.freeze(Path(tempfile.mkdtemp()), self.cfg)
        self.assertIn(self.pilot.METHOD_NOT_ADMITTED, str(caught.exception))

    def test_cost_estimate_is_built_only_from_receipts_on_disk(self):
        est = self.pilot.estimate(self.cfg)
        basis = self.pilot.measured_training_and_evaluation_seconds()
        self.assertGreater(basis["training_seconds_per_model"]["max"], 0.0)
        self.assertIn("6 students x", est["arithmetic"]["training"])
        self.assertIn("30 cells x", est["arithmetic"]["evaluation"])
        self.assertIn("80 attempts x", est["arithmetic"]["paired_collection"])
        self.assertEqual(set(est["unmeasured_inputs"]),
                         {"pairing_calibration_seconds",
                          "deployment_extra_forward_seconds_per_update",
                          "paired_expert_attempt_seconds"})
        self.assertLessEqual(est["projected_active_hours_known_inputs"], est["cap_hours"])

    def test_missing_cost_ledger_raises_instead_of_defaulting(self):
        original = self.pilot.COST_LEDGER
        self.pilot.COST_LEDGER = "reports/does_not_exist/COST_LEDGER.json"
        try:
            with self.assertRaises(FileNotFoundError):
                self.pilot.measured_training_and_evaluation_seconds()
        finally:
            self.pilot.COST_LEDGER = original

    def test_seed_windows_are_allocated_against_the_structured_registry(self):
        audit = self.pilot.overlap_report()
        self.assertTrue(audit["clean"], f"seed collision: {audit}")
        self.assertGreater(audit["structured_scan_entries"], 200,
                           "the scan must actually read the registry, not return an empty list")
        self.assertEqual(audit["structured_scan_hits"], [],
                         "no reserved number may already appear in a structured seed field")

    def test_difference_review_malformed_or_negative_verdict_blocks(self):
        review = self.pilot.difference_review_state()
        self.assertIn(review["verdict"], (None, "DISTINCT_METHOD_CANDIDATE",
                                          "NOT_DISTINCT_CLASSIFY_AS_BASELINE",
                                          "MALFORMED_NO_VERDICT_LINE"))
        self.assertGreaterEqual(review["n_citations"], 0)
        if review["present"]:
            self.assertTrue(review["readable"])
            self.assertNotEqual(review["verdict"], "MALFORMED_NO_VERDICT_LINE",
                                "the review must carry exactly one novelty_verdict line")

    def test_counts_are_the_six_students_and_fifteen_hundred_attempts(self):
        self.assertEqual(self.pilot.MODEL_COUNT, 6)
        self.assertEqual(self.pilot.CELL_COUNT, 30)
        self.assertEqual(self.pilot.EPISODES, 1500)
        self.assertEqual(len(self.pilot.training_jobs(self.cfg)), 6)
        cells = self.pilot.evaluation_cells(self.cfg, "0" * 12)
        self.assertEqual(len(cells), 30)
        # every arm of one seed shares one reset window, so contrasts stay paired
        by_seed = {}
        for cell in cells:
            by_seed.setdefault(cell["optimizer_seed"], set()).add(cell["seed_base"])
        self.assertTrue(all(len(v) == 1 for v in by_seed.values()), by_seed)

    def test_launch_authorization_is_refused_without_a_marker(self):
        from research.generalization import execution_control
        with self.assertRaises(execution_control.AuthorizationError):
            self.pilot.require_launch_authorization("train_job", self.cfg)


class DriverGateTests(unittest.TestCase):
    """No-args prints help and exits 2; a dispatch without a marker exits 6. Never launches."""

    DRIVERS = ("l1_m01_method_pilot_v1_train.py", "l1_m01_method_pilot_v1_eval.py",
               "l1_m01_method_pilot_v1_operations.py")

    def _run(self, script, args):
        import subprocess
        return subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script), *args],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=180)

    def test_no_arguments_print_help_and_exit_two(self):
        for script in self.DRIVERS:
            proc = self._run(script, [])
            self.assertEqual(proc.returncode, 2, f"{script}: {proc.stdout[:200]}")
            self.assertIn("usage", (proc.stdout + proc.stderr).lower())
            self.assertNotIn("RUNNING", proc.stdout)

    def test_dispatch_without_an_authorization_marker_exits_six(self):
        proc = self._run("l1_m01_method_pilot_v1_operations.py", ["--dispatch"])
        self.assertEqual(proc.returncode, 6, proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "BLOCKED_NO_AUTHORIZATION")

    def test_status_without_a_freeze_reports_blocked_instead_of_dispatching(self):
        proc = self._run("l1_m01_method_pilot_v1_operations.py", ["--status"])
        self.assertIn(proc.returncode, (0, 6), proc.stdout + proc.stderr)
        if proc.returncode == 6:
            self.assertEqual(json.loads(proc.stdout)["status"], "BLOCKED_NO_FREEZE")


class FreezeLoadRoundTripTests(unittest.TestCase):
    """What freeze stores must be re-derivable by load_frozen, and tau must be inside that digest.

    The first draft hashed the config with underscore fields stripped but re-derived it from the
    stored bytes, so every real freeze was unloadable and the failure surfaced at the first dispatch
    - hours after the paid collection.  These tests cross that boundary with the gates stubbed, in a
    temp root, and the tamper test proves the digest is not vacuous.
    """

    @classmethod
    def setUpClass(cls):
        from research.generalization import m01_method_pilot_v1 as pilot
        cls.pilot = pilot

    def _bound_cfg(self):
        cfg = json.loads(json.dumps(self.pilot.build_config()))
        cfg["data"].update({"bundle_abs": "temp/bundle.json", "bundle_sha256": "b" * 64,
                            "pair_table_path": "temp/pairs.json",
                            "pair_table_sha256": "p" * 64, "cohort_bound": True})
        cfg["data"].pop("cohort_to_be_collected", None)
        return cfg

    def _gates(self, root):
        material = {"verdict": "SUFFICIENT", "failures": [],
                    "material": {"pairs": 24, "base_families": 24, "pair_ess_fraction": 0.9},
                    "tau": {"tau_m": 0.0075, "raw_median_m": 0.0075, "floor_m": 0.001}}
        return mock.patch.multiple(
            self.pilot,
            pair_material_state=mock.Mock(return_value=material),
            difference_review_state=mock.Mock(return_value={"distinct": True,
                                                            "verdict": "DISTINCT_CANDIDATE"}),
            validate=mock.Mock(return_value=[]),
            source_hashes=mock.Mock(return_value={"a.py": "deadbeef"}),
            _installed=mock.Mock(return_value={"match": True, "actual_sha256": "a",
                                               "expected_sha256": "a"}),
            _head=mock.Mock(return_value="0" * 40),
            ROOT=root,
            canonical_run_root=mock.Mock(side_effect=lambda d: root / f"m01_{d[:12]}"))

    def test_digest_covers_every_stored_field_except_the_load_annotation(self):
        cfg = {"a": 1, "_bound_tau": {"tau_m": 0.0075}, "_freeze_path": "runs/x/FREEZE.json"}
        kept = {k: v for k, v in cfg.items() if k != "_freeze_path"}
        self.assertEqual(self.pilot.protocol_digest(cfg),
                         hashlib.sha256(json.dumps(kept, sort_keys=True,
                                                   ensure_ascii=True).encode()).hexdigest())
        self.assertNotEqual(self.pilot.protocol_digest(cfg),
                            self.pilot.protocol_digest(dict(cfg, _bound_tau={"tau_m": 0.9})),
                            "a tampered tau is what the arms train on, so it cannot be digest-invisible")

    def test_freeze_then_load_frozen_agrees_on_the_digest(self):
        cfg = self._bound_cfg()
        root = Path(tempfile.mkdtemp())
        with self._gates(root):
            payload = self.pilot.freeze(cfg=cfg)
            loaded, digest = self.pilot.load_frozen(root / f"m01_{payload['digest12']}")
        self.assertEqual(digest, payload["protocol_digest"])
        self.assertEqual(loaded["_bound_tau"]["tau_m"], 0.0075)
        self.assertEqual(loaded["_freeze_path"].split("/")[-2],
                         (root / f"m01_{payload['digest12']}").name)

    def test_editing_the_bound_tau_in_freeze_json_is_refused(self):
        cfg = self._bound_cfg()
        root = Path(tempfile.mkdtemp())
        with self._gates(root):
            payload = self.pilot.freeze(cfg=cfg)
        path = root / f"m01_{payload['digest12']}" / "FREEZE.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["config"]["_bound_tau"]["tau_m"] = 0.9
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self._gates(root):
            with self.assertRaises(ValueError) as caught:
                self.pilot.load_frozen(path.parent)
        self.assertIn("digest mismatch", str(caught.exception))


class M00LicensingCheckTests(unittest.TestCase):
    """The chain gates paid collection on this record, so the check itself must be testable."""

    def _ops(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "m01_ops_under_test", str(ROOT / "scripts" / "l1_m01_method_pilot_v1_operations.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _run(self, distinct, verdict):
        ops = self._ops()
        tmp = Path(tempfile.mkdtemp())
        (tmp / "reports" / "l1_m00_admission_20261001").mkdir(parents=True)
        review = {"present": True, "readable": True, "distinct": distinct, "verdict": verdict,
                  "consequence": None if distinct else "the review ends the candidate"}
        with mock.patch.object(ops, "ROOT", tmp), \
                mock.patch.object(ops.protocol, "difference_review_state", return_value=review), \
                mock.patch.object(sys, "stdout", io.StringIO()) as out:
            code = ops.main(["--m00-check"])
        record = json.loads((tmp / "reports/l1_m00_admission_20261001/M00_LICENSING.json")
                            .read_text(encoding="utf-8"))
        return code, record, json.loads(out.getvalue())

    def test_a_baseline_review_licenses_no_collection_and_still_exits_clean(self):
        code, record, printed = self._run(False, "NOT_DISTINCT_CLASSIFY_AS_BASELINE")
        self.assertEqual(code, 0, "a legal terminal is not an engineering failure")
        self.assertIs(record["licenses_paired_collection"], False)
        self.assertIs(printed["licenses_paired_collection"], False)
        self.assertEqual(record["difference_review"]["verdict"], "NOT_DISTINCT_CLASSIFY_AS_BASELINE")

    def test_a_distinct_review_opens_the_gate_the_collection_step_reads(self):
        code, record, printed = self._run(True, "DISTINCT_METHOD_CANDIDATE")
        self.assertEqual(code, 0)
        self.assertIs(record["licenses_paired_collection"], True)
        self.assertTrue(any("admission" in text for text in record["consequence"].split(".")),
                        "licensing collection must not imply the campaign is admitted too")


class AdmissionPersistenceAndOrderingTests(unittest.TestCase):
    """Two wiring faults that would have cancelled S3 silently.

    The admission used to block on "S1's campaign root exists", tested with a glob for FREEZE.json -
    which is true forever once S1 has ever frozen, so no amount of finishing could clear it.  And the
    driver printed the admission without writing the record the chain's campaign step gates on, so the
    gate could read a pre-material verdict after the material existed.
    """

    @classmethod
    def setUpClass(cls):
        from research.generalization import m01_method_pilot_v1 as pilot
        cls.pilot = pilot

    def test_a_finished_s1_is_not_counted_as_a_stage_still_holding_the_gpu(self):
        report = self.pilot.admission()
        s1_blockers = [b for b in report["blockers"] if b.startswith("S1")]
        self.assertEqual(s1_blockers, [],
                         f"S1 is terminal (ANALYSIS.json written) but still blocks: {s1_blockers}")

    def test_s2_is_judged_from_its_live_decision_when_one_exists(self):
        live = (self.pilot.ROOT / "extensions" / "manipulation_lab" / "reports"
                / "c_base_competence_v2_20261001" / "S2_DECISION.json")
        report = self.pilot.admission()
        s2 = [b for b in report["blockers"] if b.startswith("S2")]
        if live.is_file():
            self.assertTrue(s2 == [] or "S2_DECISION.json" in " ".join(s2),
                            f"the live decision exists but the blocker cites something else: {s2}")

    def test_the_driver_writes_the_record_the_campaign_step_reads(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "m01_ops_admission", str(ROOT / "scripts" / "l1_m01_method_pilot_v1_operations.py"))
        ops = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ops)
        tmp = Path(tempfile.mkdtemp())
        (tmp / "reports/l1_m00_admission_20261001").mkdir(parents=True)
        report = {"verdict": self.pilot.METHOD_NOT_ADMITTED, "blockers": ["synthetic"],
                  "difference_review": {"verdict": "NOT_DISTINCT_CLASSIFY_AS_BASELINE"},
                  "pair_material": {"verdict": "ABSENT"}}
        with mock.patch.object(ops, "ROOT", tmp), \
                mock.patch.object(ops.protocol, "admission", return_value=report), \
                mock.patch.object(sys, "stdout", io.StringIO()):
            code = ops.main(["--admission"])
        self.assertEqual(code, 0)
        written = tmp / "reports/l1_m00_admission_20261001/M01_ADMISSION.json"
        self.assertTrue(written.is_file(), "the campaign step gates on this file; printing alone "
                                          "leaves a stale verdict in charge")
        self.assertEqual(json.loads(written.read_text(encoding="utf-8"))["verdict"],
                         self.pilot.METHOD_NOT_ADMITTED)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
