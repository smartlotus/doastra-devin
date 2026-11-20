"""In-memory saved cuts for A02 synthetic checkpoint qualification."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

from numpy.random import Generator

from .bank import PlanBank
from .ledger import CounterLedger
from .proposals import ObservationWindow, PolicyFrame


@dataclass(frozen=True, slots=True)
class ForkState:
    window: ObservationWindow
    bank: PlanBank
    active_plan_id: str | None
    ledger: CounterLedger
    policy_rng: Generator
    shadow_rng: Generator


@dataclass(frozen=True, slots=True)
class SavedCut:
    _native_packet: dict
    _state: ForkState
    control: int
    observation_sha256: str


def capture_cut(backend, state: ForkState, *, capture_native) -> SavedCut:
    """Bind an independent copy of controller state to a native codec packet."""
    control = state.window.current.control
    if backend.env.current_step != control:
        raise ValueError("Controller history and physical control differ")
    if state.active_plan_id is not None:
        active_plan = state.bank.get(state.active_plan_id)
        if active_plan is None or active_plan.available_at > control:
            raise ValueError("Active plan is missing or has not arrived")
    if state.policy_rng.bit_generator is state.shadow_rng.bit_generator:
        raise ValueError("Policy and shadow queries require separate RNG streams")

    raw_history = [state.window.previous.model_observation(), state.window.current.model_observation()]
    packet = capture_native(backend, raw_history)
    if packet["current_step"] != control:
        raise ValueError("Native packet and physical control differ")
    return SavedCut(deepcopy(packet), deepcopy(state), control, state.window.observation_sha256)


def restore_cut(backend, cut: SavedCut, *, restore_native, charge_restore) -> ForkState:
    """Restore one branch and return only policy-visible history.

    The branch-local ledger returns to the cut. The run owner supplies a
    separate cumulative restore charge to the native codec.
    """
    history = restore_native(backend, deepcopy(cut._native_packet), charge_restore)
    if backend.env.current_step != cut.control or len(history) != 2:
        raise ValueError("Restored history or physical control differs from saved cut")
    window = ObservationWindow(
        PolicyFrame.capture(max(0, cut.control - 1), history[0]),
        PolicyFrame.capture(cut.control, history[1]),
    )
    if window.observation_sha256 != cut.observation_sha256:
        raise ValueError("Restored history differs from saved cut")

    return replace(deepcopy(cut._state), window=window)
