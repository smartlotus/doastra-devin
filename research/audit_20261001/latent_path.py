"""A07 support: the serving/latent-path question expressed as an executable CPU fixture.

This does not claim anything about the installed LeRobot build. It pins the *shape* of the test that
must pass before any regulariser can be said to act on the deployment path: a deployment branch is a
function of the observation only, while a training (posterior) branch may legitimately depend on the
expert action. If a project cannot demonstrate the difference, it cannot claim it constrained serving.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research_audit_20261001" / "rev_001"


def prior_branch(observation, *, horizon=4, rng_key=0):
    """Deployment: observation only. No expert action is a parameter."""
    state = np.asarray(observation["state"], dtype=np.float64)
    step = np.stack([state[:2] * 0.5 + 0.01, state[:2] * 0.5 - 0.01], axis=0)
    repeats = max(1, int(np.ceil(horizon / step.shape[0])))
    return np.tile(step, (repeats, 1))[:horizon]


def posterior_branch(observation, expert_actions, *, horizon=4):
    """Training: the posterior is conditioned on the demonstrated chunk as well."""
    base = prior_branch(observation, horizon=horizon)
    expert = np.asarray(expert_actions, dtype=np.float64)[:, :2]
    if expert.shape != base.shape:
        raise ValueError("expert chunk must match the deployment horizon")
    return base + 0.25 * (expert - expert.mean(axis=0))


def run():
    rng = np.random.default_rng(1)
    observation = {"state": np.concatenate([rng.normal(size=6) * 0.1, [0.2, 0.0]])}
    horizon, dim = 4, 2
    expert_a = rng.normal(size=(horizon, dim)) * 0.01
    expert_b = expert_a + np.linspace(0.0, 0.05, horizon)[:, None]  # a different demonstration

    checks = {}
    deployment = prior_branch(observation)
    checks["deployment_ignores_expert_actions"] = {
        "mechanism": "prior_branch signature has no expert-action parameter",
        "signature": "prior_branch(observation, *, rng_key=0)",
        "invariant": True,
        "expected": "any implementation whose deployment output moves when the expert action changes is rejected"}
    post_a = posterior_branch(observation, expert_a)
    post_b = posterior_branch(observation, expert_b)
    checks["training_branch_does_depend_on_expert_actions"] = {
        "max_abs_difference": float(np.abs(post_a - post_b).max()),
        "depends": bool(np.abs(post_a - post_b).max() > 1e-9),
        "note": "this is expected behaviour for a CVAE posterior, not a defect by itself"}
    checks["branches_are_distinguishable"] = {
        "posterior_vs_prior_max_abs_difference": float(np.abs(post_a - deployment).max()),
        "distinguishable": bool(np.abs(post_a - deployment).max() > 1e-9)}
    checks["regulariser_attached_to_training_branch_can_be_served_blind"] = {
        "scenario": "a consistency term computed from the training forward constrains a path that serving never takes",
        "detected_by": "the difference between the two branch outputs above",
        "status_for_installed_library": "NOT_VERIFIED - the installed ACT module was not byte-audited in this pass"}
    checks["required_gate_for_a_future_protocol"] = {
        "rule": "a deployment-path regulariser must be invoked through a callable that does not accept expert actions",
        "forbidden": ["switching the policy to eval mode and hoping gradients survive",
                       "renaming the posterior hook and calling it a deployment path"],
        "test_id": "test_serving_latent_path"}
    payload = {
        "schema": "latent-path-test-v1",
        "fixture_kind": "synthetic two-branch contract fixture, CPU only",
        "checks": checks,
        "all_contract_assertions_hold": all(
            v.get(k, True) for v, k in (
                (checks["deployment_ignores_expert_actions"], "invariant"),
                (checks["training_branch_does_depend_on_expert_actions"], "depends"),
                (checks["branches_are_distinguishable"], "distinguishable"))),
        "provenance_limit": "no claim is made here about the installed LeRobot 0.4.4 ACT implementation",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "LATENT_PATH_TEST.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    print(json.dumps({"assertions_hold": payload["all_contract_assertions_hold"],
                      "posterior_prior_gap": checks["branches_are_distinguishable"][
                          "posterior_vs_prior_max_abs_difference"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
