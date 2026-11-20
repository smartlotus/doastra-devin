"""CPU-only AB-A execution interface primitives.

These modules are preparation for qualification. They do not load a policy,
advance a simulator, or decide scientific outcomes.
"""

from .interface import AdoptionAction, GateFeatures, PlanSpec
from .bank import PlanBank, PlanSelection
from .gate import FixedAdoptionRule
from .ledger import CounterLedger

__all__ = [
    "AdoptionAction",
    "CounterLedger",
    "FixedAdoptionRule",
    "GateFeatures",
    "PlanBank",
    "PlanSelection",
    "PlanSpec",
]
