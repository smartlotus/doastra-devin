"""Run the bounded, synthetic A02 engineering qualification fixture.

This fixture exercises the controller contracts without loading a model or
advancing PushT.  It is deliberately separate from the scientific A03 path:
the receipt is engineering-only and cannot qualify a teacher, a native
environment, or a learned adoption rule.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.random import Generator, default_rng

from .bank import PlanBank
from .fork_state import ForkState, SavedCut, capture_cut, restore_cut
from .interface import AdoptionAction, PlanSpec
from .ledger import CounterLedger
from .proposals import JOINTS, ObservationWindow, PolicyFrame, query_proposal


ROOTS = 8
BRANCHES = (AdoptionAction.CONTINUE, AdoptionAction.REPLACE)
CONTROLS_PER_BRANCH = 32


def _observation(root_seed: int, control: int) -> dict[str, object]:
    value = (root_seed * 17 + control * 13) % 251
    side = (root_seed * 7 + control * 5) % 251
    return {
        "cam_top": np.full((224, 224, 3), value, dtype=np.uint8),
        "cam_side": np.full((224, 224, 3), side, dtype=np.uint8),
        **dict.fromkeys(JOINTS, float((control % 11) / 10.0)),
    }


def _window(root_seed: int, control: int) -> ObservationWindow:
    current = PolicyFrame.capture(control, _observation(root_seed, control))
    previous = current if control == 0 else PolicyFrame.capture(control - 1, _observation(root_seed, control - 1))
    return ObservationWindow(previous, current)


def _state_key(state: dict) -> str:
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def _plan_json(plan: PlanSpec) -> dict[str, object]:
    return {
        "plan_id": plan.plan_id,
        "queried_at": plan.queried_at,
        "available_at": plan.available_at,
        "actions": [list(action) for action in plan.actions],
        "source_id": plan.source_id,
    }


def _plan_from_json(data: dict[str, object]) -> PlanSpec:
    return PlanSpec(
        str(data["plan_id"]),
        int(data["queried_at"]),
        int(data["available_at"]),
        tuple(tuple(float(value) for value in action) for action in data["actions"]),
        str(data["source_id"]),
    )


def _checkpoint(root_seed: int, state: ForkState, trace: list[str]) -> dict[str, object]:
    return {
        "schema": "ab-a-a02-synthetic-stop-resume-checkpoint-v1",
        "root_seed": root_seed,
        "current_control": state.window.current.control,
        "observation_sha256": state.window.observation_sha256,
        "active_plan_id": state.active_plan_id,
        "plans": [_plan_json(plan) for plan in state.bank._plans.values()],
        "ledger": state.ledger.snapshot(),
        "policy_rng_state": deepcopy(state.policy_rng.bit_generator.state),
        "shadow_rng_state": deepcopy(state.shadow_rng.bit_generator.state),
        "trace": trace,
    }


def _restore_checkpoint(data: dict[str, object]) -> tuple[ForkState, list[str]]:
    root_seed = int(data["root_seed"])
    bank = PlanBank()
    for plan in data["plans"]:
        bank.add(_plan_from_json(plan))
    policy_rng = default_rng()
    shadow_rng = default_rng()
    policy_rng.bit_generator.state = data["policy_rng_state"]
    shadow_rng.bit_generator.state = data["shadow_rng_state"]
    state = ForkState(
        _window(root_seed, int(data["current_control"])),
        bank,
        data["active_plan_id"],
        CounterLedger(**{key: int(value) for key, value in data["ledger"].items()}),
        policy_rng,
        shadow_rng,
    )
    if state.window.observation_sha256 != data["observation_sha256"]:
        raise AssertionError("durable checkpoint changed the observation window")
    return state, [str(item) for item in data["trace"]]


def _capture_native(backend: SimpleNamespace, history: list[dict]) -> dict[str, object]:
    return {"current_step": backend.env.current_step, "window": deepcopy(history)}


def _restore_native(backend: SimpleNamespace, packet: dict[str, object], charge_restore) -> list[dict]:
    charge_restore()
    backend.env.current_step = int(packet["current_step"])
    return deepcopy(packet["window"])


def _synthetic_actions(rng: Generator, _: list[dict]) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(6, 2)).astype(np.float32)


def _run_branch(
    backend: SimpleNamespace,
    cut: SavedCut,
    root_seed: int,
    adoption: AdoptionAction,
    *,
    restore_state: ForkState | None = None,
    trace_prefix: list[str] | None = None,
    stop_after: int | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[ForkState, list[str], dict[str, object] | None]:
    state = restore_state or restore_cut(
        backend,
        cut,
        restore_native=_restore_native,
        charge_restore=lambda: None,
    )
    trace = list(trace_prefix or [])
    checkpoint = None
    start = state.window.current.control + 1 if trace_prefix is not None else state.window.current.control
    for control in range(start, CONTROLS_PER_BRANCH):
        if state.window.current.control != control:
            state = replace(state, window=_window(root_seed, control))
            backend.env.current_step = control

        policy_before_shadow = _state_key(deepcopy(state.policy_rng.bit_generator.state))
        query_proposal(
            lambda frames: _synthetic_actions(state.shadow_rng, frames),
            state.window,
            state.ledger,
            layout="fte6",
            source_id="synthetic-shadow",
            plan_id=f"shadow-{root_seed}-{control}",
            available_at=control,
            shadow=True,
        )
        if _state_key(state.policy_rng.bit_generator.state) != policy_before_shadow:
            raise AssertionError("shadow query consumed policy RNG")

        proposal = query_proposal(
            lambda frames: _synthetic_actions(state.policy_rng, frames),
            state.window,
            state.ledger,
            layout="fte6",
            source_id=f"synthetic-source-{root_seed}",
            plan_id=f"active-{root_seed}-{control}",
            available_at=control,
        )
        state.bank.add(proposal.plan)
        selection = state.bank.resolve(
            old_plan_id=state.active_plan_id,
            new_plan_id=proposal.plan.plan_id,
            control=control,
            adoption=adoption,
        )
        state.ledger.record_adoption(
            replaced=selection.reason == "REPLACE_REQUESTED",
            forced=selection.reason == "FORCED_NO_LEGAL_OLD",
        )
        state.ledger.record_control()
        state = replace(state, active_plan_id=selection.plan.plan_id)
        trace.append(
            json.dumps(
                {
                    "control": control,
                    "plan": selection.plan.plan_id,
                    "lane": selection.lane,
                    "reason": selection.reason,
                    "action": selection.action,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )

        if stop_after is not None and control + 1 == stop_after:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required for a stopped branch")
            checkpoint = _checkpoint(root_seed, state, trace)
            checkpoint_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
            break
    digest = hashlib.sha256("".join(trace).encode()).hexdigest()
    return state, [digest], checkpoint


def run(output: Path) -> dict[str, object]:
    backend = SimpleNamespace(env=SimpleNamespace(current_step=0))
    restore_attempts = 0
    branch_receipts: list[dict[str, object]] = []
    for root_index in range(ROOTS):
        root_seed = 6101 + root_index
        bank = PlanBank()
        bank.add(PlanSpec("initial-old", 0, 0, ((0.0, 0.0),) * 6, f"source-{root_seed}"))
        initial = ForkState(
            _window(root_seed, 0),
            bank,
            "initial-old",
            CounterLedger(),
            default_rng(root_seed),
            default_rng(root_seed + 10_000),
        )
        backend.env.current_step = 0
        cut = capture_cut(backend, initial, capture_native=_capture_native)
        for adoption in BRANCHES:
            before = restore_attempts
            state, digest, _ = _run_branch(backend, cut, root_seed, adoption)
            restore_attempts += 1
            branch_receipts.append(
                {
                    "root_index": root_index,
                    "root_seed": root_seed,
                    "branch": adoption.value,
                    "controls": state.ledger.control_count,
                    "queries": state.ledger.query_count,
                    "shadow_queries": state.ledger.shadow_query_count,
                    "forced": state.ledger.forced_count,
                    "digest": digest[0],
                    "restore_attempts": restore_attempts - before,
                }
            )

    # A real file checkpoint is used for one branch, then resumed and compared
    # with an uninterrupted run from the same native cut.
    checkpoint_path = output.with_name(output.stem + "_CHECKPOINT.json")
    root_seed = 6101
    bank = PlanBank()
    bank.add(PlanSpec("initial-old", 0, 0, ((0.0, 0.0),) * 6, f"source-{root_seed}"))
    initial = ForkState(
        _window(root_seed, 0), bank, "initial-old", CounterLedger(),
        default_rng(root_seed), default_rng(root_seed + 10_000),
    )
    backend.env.current_step = 0
    cut = capture_cut(backend, initial, capture_native=_capture_native)
    full, full_digest, _ = _run_branch(backend, cut, root_seed, AdoptionAction.REPLACE)
    stopped, stopped_digest, _ = _run_branch(
        backend,
        cut,
        root_seed,
        AdoptionAction.REPLACE,
        stop_after=16,
        checkpoint_path=checkpoint_path,
    )
    resumed_state, resumed_trace = _restore_checkpoint(json.loads(checkpoint_path.read_text(encoding="utf-8")))
    resumed, resumed_digest, _ = _run_branch(
        backend,
        cut,
        root_seed,
        AdoptionAction.REPLACE,
        restore_state=resumed_state,
        trace_prefix=resumed_trace,
    )
    if full_digest[0] != resumed_digest[0] or full.ledger.snapshot() != resumed.ledger.snapshot():
        raise AssertionError("STOP/resume diverged from uninterrupted synthetic branch")
    if stopped.ledger.control_count != 16 or stopped_digest[0] == full_digest[0]:
        raise AssertionError("synthetic STOP checkpoint did not stop at control 16")

    return {
        "schema": "ab-a-a02-synthetic-qualification-v1",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "scope": "ENGINEERING_ONLY_SYNTHETIC_512_CONTROLS",
        "roots": ROOTS,
        "branches_per_root": len(BRANCHES),
        "controls_per_branch": CONTROLS_PER_BRANCH,
        "total_controls": sum(item["controls"] for item in branch_receipts),
        "total_policy_queries": sum(item["queries"] for item in branch_receipts),
        "total_shadow_queries": sum(item["shadow_queries"] for item in branch_receipts),
        "restore_attempts": restore_attempts,
        "shadow_policy_rng_isolated": True,
        "stop_resume_continuous_digest": True,
        "stop_resume_checkpoint": str(checkpoint_path),
        "stop_resume_control": 16,
        "branch_receipts": branch_receipts,
        "formal_a02_open": True,
        "native_controls": 0,
        "model_queries": 0,
        "optimizer_steps": 0,
        "status": "SYNTHETIC_QUALIFICATION_PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(args.output), indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
