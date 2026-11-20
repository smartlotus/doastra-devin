"""Side-effect-free AB-A interface records for A02 qualification.

The records are intentionally smaller than a runtime adapter. They encode the
alignment and truth-separation invariants that a future runtime must satisfy.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable


class AdoptionAction(str, Enum):
    CONTINUE = "continue"
    REPLACE = "replace"


def _control(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _xy_pair(value: Iterable[float], name: str) -> tuple[float, float]:
    pair = tuple(value)
    if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pair):
        raise ValueError(f"{name} must be a finite absolute XY pair")
    return float(pair[0]), float(pair[1])


@dataclass(frozen=True, slots=True)
class PlanSpec:
    """An action chunk with explicit query and arrival times.

    ``actions[k]`` targets the physical control ``queried_at + k``. A plan can
    only be served after ``available_at`` and before its final lane expires.
    """

    plan_id: str
    queried_at: int
    available_at: int
    actions: tuple[tuple[float, float], ...]
    source_id: str

    def __post_init__(self) -> None:
        if not self.plan_id or not self.source_id:
            raise ValueError("plan_id and source_id are required")
        queried_at = _control(self.queried_at, "queried_at")
        available_at = _control(self.available_at, "available_at")
        if available_at < queried_at:
            raise ValueError("available_at cannot precede queried_at")
        actions = tuple(_xy_pair(action, "action") for action in self.actions)
        if not actions:
            raise ValueError("actions must contain at least one lane")
        object.__setattr__(self, "queried_at", queried_at)
        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "actions", actions)

    def legal_at(self, control: int) -> bool:
        control = _control(control, "control")
        lane = control - self.queried_at
        return self.available_at <= control and 0 <= lane < len(self.actions)

    def lane_at(self, control: int) -> int:
        if not self.legal_at(control):
            raise ValueError("plan is unavailable or expired")
        return control - self.queried_at

    def action_at(self, control: int) -> tuple[float, float]:
        return self.actions[self.lane_at(control)]


@dataclass(frozen=True, slots=True)
class GateFeatures:
    """Deployment-visible features only.

    Outcome truth is deliberately absent. A future label record must live in a
    separate training/evaluation structure and must never be passed here.
    """

    control: int
    rgb_history_hash: str
    proprioception: tuple[float, ...]
    executed_history_hash: str
    old_plan_id: str | None
    new_plan_id: str | None
    old_age: int | None
    old_remaining: int | None
    aligned_action_delta_l2: float | None

    def __post_init__(self) -> None:
        _control(self.control, "control")
        if not self.rgb_history_hash or not self.executed_history_hash:
            raise ValueError("observation history hashes are required")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in self.proprioception):
            raise ValueError("proprioception must contain finite numbers")
        for value, name in ((self.old_age, "old_age"), (self.old_remaining, "old_remaining")):
            if value is not None:
                _control(value, name)
        if self.aligned_action_delta_l2 is not None and (
            isinstance(self.aligned_action_delta_l2, bool)
            or not isinstance(self.aligned_action_delta_l2, (int, float))
            or not math.isfinite(self.aligned_action_delta_l2)
            or self.aligned_action_delta_l2 < 0
        ):
            raise ValueError("aligned_action_delta_l2 must be a finite nonnegative number")
