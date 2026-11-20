"""Adoption-rule interfaces for AB-A qualification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .interface import AdoptionAction, GateFeatures


class AdoptionRule(Protocol):
    def decide(self, features: GateFeatures) -> AdoptionAction:
        """Choose only between continue and replace using deployment inputs."""


@dataclass(frozen=True, slots=True)
class FixedAdoptionRule:
    """Deterministic CPU fixture; explicitly not a learned scientific gate."""

    action: AdoptionAction = AdoptionAction.CONTINUE

    def decide(self, features: GateFeatures) -> AdoptionAction:
        if not isinstance(features, GateFeatures):
            raise TypeError("features must be GateFeatures")
        return self.action
