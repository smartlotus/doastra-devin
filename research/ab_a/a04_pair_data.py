"""Deployment features and paired full-episode labels for A04.

Feature values follow FEATURE_FIELDS. Joint readings use the native observation
units, XY targets are absolute metres, and ages are control counts. A masked
lane has a zero XY placeholder and a zero mask. Identity hashes and outcomes
are evidence fields and never enter the feature vector.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from numbers import Real
import re

from .interface import AdoptionAction, PlanSpec
from .proposals import JOINTS, ObservationWindow


HORIZON = 6
FEATURE_SCHEMA = 'ab-a-a04-aligned-features-v1'
PAIR_SCHEMA = 'ab-a-a04-paired-outcome-v1'
FEATURE_FIELDS = (
    *(f'{frame}.{joint}' for frame in ('previous', 'current') for joint in JOINTS),
    'previous_action.x_m', 'previous_action.y_m',
    *(f'{plan}.t_plus_{lane}.{field}' for plan in ('old', 'new') for lane in range(HORIZON)
      for field in ('x_m', 'y_m', 'mask')),
    'old.age', 'old.remaining', 'new.age', 'new.remaining',
)


def finite_values(values, size, name):
    if not isinstance(values, Iterable):
        raise ValueError(f'{name} is required')
    values = tuple(values)
    if len(values) != size or any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in values):
        raise ValueError(f'{name} requires {size} finite numeric values')
    return tuple(float(x) for x in values)


def aligned_features(window: ObservationWindow, *, previous_action_xy, old: PlanSpec, new: PlanSpec) -> tuple[float, ...]:
    """Build features at the current control from an old and a new arrived plan."""
    if not isinstance(window, ObservationWindow) or not isinstance(old, PlanSpec) or not isinstance(new, PlanSpec):
        raise ValueError('Adjacent observation window and both plans are required')
    control = window.current.control
    if type(control) is not int or control < 1 or window.previous.control != control-1:
        raise ValueError('A cut requires adjacent frames and a previously executed control')
    if old.source_id != new.source_id or old.plan_id == new.plan_id or old.queried_at >= new.queried_at:
        raise ValueError('Old and new must be distinct chronological plans from the same source')
    inputs = [*finite_values(window.previous.joints, len(JOINTS), 'Previous joints'),
              *finite_values(window.current.joints, len(JOINTS), 'Current joints'),
              *finite_values(previous_action_xy, 2, 'Previous executed XY')]
    ages = []
    for plan in (old, new):
        if len(plan.actions) != HORIZON or not plan.legal_at(control):
            raise ValueError('Both six-lane plans must have arrived and remain legal at the cut')
        age = plan.lane_at(control)
        ages.extend((float(age), float(HORIZON-age)))
        for offset in range(HORIZON):
            target = control+offset
            if plan.legal_at(target):
                inputs.extend((*plan.action_at(target), 1.0))
            else:
                inputs.extend((0.0, 0.0, 0.0))
    return (*inputs, *ages)


@dataclass(frozen=True, slots=True)
class CutSlot:
    """One frozen training position, retained even if the cut was unavailable."""

    cut_id: str
    root_id: str
    order: int
    control: int
    head: int
    source_id: str

    def __post_init__(self):
        if (any(not isinstance(v, str) or not v for v in (self.cut_id, self.root_id, self.source_id))
                or type(self.order) is not int or self.order < 0
                or type(self.control) is not int or not 0 < self.control < 1000
                or type(self.head) is not int or self.head <= 0):
            raise ValueError('Invalid frozen A04 cut slot')


@dataclass(frozen=True, slots=True)
class CutIdentity:
    """Shared pre-intervention identity. source_sha256 pins the policy bytes."""

    slot: CutSlot
    native_sha256: str
    queue_sha256: str
    rng_sha256: str
    source_sha256: str

    def __post_init__(self):
        if not isinstance(self.slot, CutSlot) or any(
                not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value)
                for value in (self.native_sha256, self.queue_sha256, self.rng_sha256, self.source_sha256)):
            raise ValueError('A04 cut requires exact native, queue, RNG and source hashes')


VALID_OUTCOMES = frozenset({'SUCCESS', 'VALID_POLICY_FAILURE'})
MISSING_OUTCOMES = frozenset({'TECHNICAL_UNKNOWN', 'INVALID_INITIAL', 'NOT_RUN'})


@dataclass(frozen=True, slots=True)
class BranchOutcome:
    """Outcome for the entire original native horizon, or an explicit missing outcome."""

    cut: CutIdentity
    action: AdoptionAction
    status: str
    committed: bool
    full_success: bool | None = None
    reason: str | None = None

    def __post_init__(self):
        if not isinstance(self.cut, CutIdentity) or not isinstance(self.action, AdoptionAction) or type(self.committed) is not bool:
            raise ValueError('A04 branch must bind a cut, intervention and commit disposition')
        if self.status in VALID_OUTCOMES:
            if type(self.full_success) is not bool or self.full_success != (self.status == 'SUCCESS'):
                raise ValueError('A04 complete outcome must declare its original full-success boolean')
        elif self.status in MISSING_OUTCOMES:
            if self.full_success is not None:
                raise ValueError('A04 missing outcome cannot carry a success label')
        else:
            raise ValueError('Unrecognized A04 branch outcome')


@dataclass(frozen=True, slots=True)
class PairedLabel:
    slot: CutSlot
    label: int | None
    continue_status: str
    replace_status: str
    missing_reasons: tuple[str, ...]


def paired_label(slot: CutSlot, cut: CutIdentity | None, *, continue_outcome: BranchOutcome | None = None,
                 replace_outcome: BranchOutcome | None = None, cut_missing_reason: str | None = None) -> PairedLabel:
    """Return a signed full-success label only for a matched committed pair."""
    if cut is not None and cut.slot != slot:
        raise ValueError('A04 cut does not match the frozen slot')
    reasons, outcomes = [], []
    if cut is None:
        reasons.append(cut_missing_reason or 'CUT_UNAVAILABLE')
    elif cut_missing_reason is not None:
        raise ValueError('A materialized A04 cut cannot be marked missing')
    statuses = []
    for action, branch in ((AdoptionAction.CONTINUE, continue_outcome), (AdoptionAction.REPLACE, replace_outcome)):
        if branch is None:
            statuses.append('MISSING_BRANCH')
            reasons.append(f'{action.value}:MISSING_BRANCH')
            continue
        if cut is None or branch.cut != cut or branch.action is not action:
            raise ValueError('A04 branch intervention or shared cut identity differs')
        statuses.append(branch.status)
        if branch.status not in VALID_OUTCOMES or not branch.committed:
            disposition = branch.status if branch.status not in VALID_OUTCOMES else 'UNCOMMITTED'
            reasons.append(f'{action.value}:{disposition}' + (f':{branch.reason}' if branch.reason else ''))
        else:
            outcomes.append(int(branch.full_success))
    label = outcomes[1]-outcomes[0] if not reasons else None
    return PairedLabel(slot, label, *statuses, tuple(reasons))


def grouped_labels(planned: Iterable[CutSlot], labels: Iterable[PairedLabel]) -> dict[str, tuple[PairedLabel, ...]]:
    """Group by root in frozen order, filling unavailable slots without renumbering."""
    planned = tuple(planned)
    index = {slot.cut_id: slot for slot in planned}
    if len(index) != len(planned) or any(a.order >= b.order for a, b in zip(planned, planned[1:])):
        raise ValueError('A04 cut plan must be unique and in frozen order')
    by_id = {}
    for label in labels:
        cut_id = label.slot.cut_id
        if cut_id in by_id or index.get(cut_id) != label.slot:
            raise ValueError('Duplicate or foreign A04 cut label')
        by_id[cut_id] = label
    groups = {}
    for slot in planned:
        label = by_id.get(slot.cut_id)
        if label is None:
            label = paired_label(slot, None)
        groups.setdefault(slot.root_id, []).append(label)
    return {root_id: tuple(rows) for root_id, rows in groups.items()}
