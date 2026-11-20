"""Fixed-model closed-loop quality evaluation: plan builder, unit keys, receipt
flow and failure accounting for P-EVAL-V2.

The control plane (what runs, in which order, what counts as committed, how
failures are classified) is implemented and CPU-verified here. The actual
MuJoCo rollout adapter is deliberately bound to the licensed engineering
prefix: `evaluate-fixed-models` refuses to run unless an executor is supplied
by the licensed run wrapper, so a CPU-verified control plane can never be
mistaken for executed rollouts.
"""
from __future__ import annotations

from . import execution
from .protocol import CONDITION_IDS  # noqa: F401 - re-exported for the CLI

CONDITIONS = ("home", "joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020")


def build_quality_plan(protocol, models_catalog=None):
    """250 planned episodes for the two registered models: 5 conditions x 25
    shared registered collision-free base resets, each executed once per model.
    One attempt per reset per model - Diffusion is never retried until success.
    models_catalog may be None (status/analysis paths); weights facts are then
    omitted from the planned units, but unit ids stay identical because they
    hash only protocol_id, model_id, condition and reset_seed."""
    models = protocol["models"]
    resets = protocol["conditions"]["shared_base_resets"]
    base = protocol["seed_policy"]["env_reset_base"]
    by_id = ({m["model_id"]: m for m in models_catalog["entries"]}
             if models_catalog and "entries" in models_catalog else {})
    units = []
    for model in models:
        record = by_id.get(model["model_id"], {})
        for condition in CONDITIONS:
            for offset in range(resets):
                reset_seed = base + offset
                inference_seed = 1000000 + reset_seed
                units.append({
                    "unit_id": execution.unit_id(protocol["protocol_id"],
                                                 model["model_id"], condition,
                                                 reset_seed),
                    "model_id": model["model_id"],
                    "weights_sha256": record.get("weights_sha256"),
                    "condition": condition,
                    "reset_seed": reset_seed,
                    "inference_seed": inference_seed,
                    "serving_variant": model["serving_variant"],
                    "obs_history": model["obs_history"],
                    "horizon": model["horizon"],
                    "executed_chunk_length": model["executed_chunk_length"],
                })
    return units


class MockExecutor:
    """Deterministic stand-in for the MuJoCo path; tests drive every branch.
    Receipts written through this executor are permanently marked executor=mock
    so a rehearsal can never be read as a real measurement."""

    executor_kind = "mock"

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def run_episode(self, unit):
        self.calls.append(unit["unit_id"])
        outcome = self.outcomes.get(unit["unit_id"], {"success": False, "reason": "timeout"})
        return {"success": bool(outcome.get("success")),
                "failure_type": None if outcome.get("success") else
                outcome.get("reason", "timeout"),
                "steps": outcome.get("steps", 1000)}


def execute_quality_plan(protocol, units, executor, run_root, budget, stop_check):
    """Run uncommitted units in the frozen order. Returns the derived status;
    a budget stop is BUDGET_EXHAUSTED, never COMPLETE."""
    for unit in units:
        if execution.valid_receipt(run_root, unit["unit_id"]) is not None:
            continue
        if stop_check():
            break
        if budget.exhausted():
            break
        start = budget.clock()
        outcome = executor.run_episode(unit)
        elapsed = (budget.clock() - start) * 1000.0
        budget.charge(f"episode:{unit['unit_id'][:12]}", elapsed / 1000.0)
        execution.commit_receipt(run_root, unit["unit_id"],
                                 {"kind": "quality",
                                  "protocol_id": protocol["protocol_id"],
                                  "executor": getattr(executor, "executor_kind", "unknown"),
                                  **unit, **outcome})
    expected = [u["unit_id"] for u in units]
    return execution.run_status(run_root, expected)
