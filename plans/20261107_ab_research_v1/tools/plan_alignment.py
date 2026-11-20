"""Pure timing-reference prototype for A. NOT a learned gate or a robot runtime.

Integer times are control indices in an explicitly chosen timing convention.
Physics, observed histories, query charging and action-envelope enforcement are
not implemented here and must be qualified by the executing project owner.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Plan:
    plan_id: str
    queried_at: int
    available_at: int
    targets: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not self.plan_id or not self.targets:
            raise ValueError('Plan identity and targets must not be empty')
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (self.queried_at, self.available_at)):
            raise ValueError('Control times must be nonnegative integers')
        if self.available_at < self.queried_at:
            raise ValueError('A plan cannot arrive before it was queried')
        if any(len(x) != 2 or not all(math.isfinite(v) for v in x) for x in self.targets):
            raise ValueError('Targets must be finite absolute XY pairs')

    def legal_at(self, control: int) -> bool:
        if isinstance(control, bool) or not isinstance(control, int) or control < 0:
            raise ValueError('control must be a nonnegative integer')
        return self.available_at <= control and 0 <= control - self.queried_at < len(self.targets)

    def target_at(self, control: int) -> tuple[float, float]:
        if not self.legal_at(control):
            raise ValueError('Plan unavailable or expired; do not repeat its final target')
        return self.targets[control - self.queried_at]


def select_plan(old: Plan | None, new: Plan | None, control: int, adopt_new: bool) -> tuple[Plan, str]:
    """Reference semantics only. No confidence or scientific gate is inferred."""
    old_ok = old is not None and old.legal_at(control)
    new_ok = new is not None and new.legal_at(control)
    if new_ok and (adopt_new or not old_ok):
        return new, 'ADOPT_REQUESTED' if old_ok else 'FORCED_NO_LEGAL_OLD'
    if old_ok:
        return old, 'CONTINUE_ALIGNED_OLD'
    raise ValueError('NO_LEGAL_PLAN: runtime must apply its frozen fail/stop rule')
