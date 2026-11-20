"""Plan-bank semantics for the AB-A A02 qualification fixture."""
from __future__ import annotations

from dataclasses import dataclass

from .interface import AdoptionAction, PlanSpec


@dataclass(frozen=True, slots=True)
class PlanSelection:
    plan: PlanSpec
    action: tuple[float, float]
    reason: str
    lane: int


class PlanBank:
    """Small deterministic store; no inference or simulator side effects."""

    def __init__(self) -> None:
        self._plans: dict[str, PlanSpec] = {}

    def add(self, plan: PlanSpec) -> None:
        if plan.plan_id in self._plans:
            raise ValueError(f"duplicate plan_id: {plan.plan_id}")
        self._plans[plan.plan_id] = plan

    def get(self, plan_id: str | None) -> PlanSpec | None:
        return None if plan_id is None else self._plans.get(plan_id)

    def resolve(
        self,
        *,
        old_plan_id: str | None,
        new_plan_id: str | None,
        control: int,
        adoption: AdoptionAction,
    ) -> PlanSelection:
        old = self.get(old_plan_id)
        new = self.get(new_plan_id)
        old_ok = old is not None and old.legal_at(control)
        new_ok = new is not None and new.legal_at(control)
        if new_ok and (adoption is AdoptionAction.REPLACE or not old_ok):
            assert new is not None
            return PlanSelection(
                plan=new,
                action=new.action_at(control),
                reason="REPLACE_REQUESTED" if old_ok else "FORCED_NO_LEGAL_OLD",
                lane=new.lane_at(control),
            )
        if old_ok:
            assert old is not None
            return PlanSelection(
                plan=old,
                action=old.action_at(control),
                reason="CONTINUE_ALIGNED_OLD",
                lane=old.lane_at(control),
            )
        raise ValueError("NO_LEGAL_PLAN: runtime must apply its frozen fail/stop rule")
