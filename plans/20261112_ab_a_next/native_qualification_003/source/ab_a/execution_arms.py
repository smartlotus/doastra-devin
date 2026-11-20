"""Synchronous six-arm A03 decision engine for a single PushT episode."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .bank import PlanBank
from .interface import AdoptionAction
from .ledger import CounterLedger
from .pace_pusht import Calibration, Schedule, schedule
from .proposals import ObservationWindow, RecordedProposal, query_proposal
from .random_delay import RandomDelay


HORIZON = 6
TE_COEFFICIENT = .01
ARMS = frozenset({'H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow'})
QueryKind = Literal['active', 'shadow']


@dataclass(frozen=True, slots=True)
class Query:
    source_id: str
    query_control: int
    available_control: int
    input_control: int
    input_window_sha256: str
    raw_actions: tuple[tuple[float, float], ...]
    served_actions: tuple[tuple[float, float], ...]
    shadow: bool
    lag: int = 0


@dataclass(frozen=True, slots=True)
class Contribution:
    plan_id: str
    source_id: str
    input_control: int
    lane: int
    raw_lane: int
    weight: float


@dataclass(frozen=True, slots=True)
class Decision:
    control: int
    action: tuple[float, float]
    queries: tuple[Query, ...]
    contributions: tuple[Contribution, ...]
    reason: str
    forced: bool
    next_query_at: int
    pace_schedule: Schedule | None


class ExecutionArm:
    """Call decide once per control, then acknowledge a returned native step.

    ``predict(frames, generator)`` returns the selected policy's raw physical
    chunk. The runner reserves durable costs and validates the action envelope
    before native execution. Inference never advances the physical clock.
    """

    def __init__(self, arm, *, source_id, layout, policy_seed, shadow_seed=None,
                 shadow_controls=None, lag_seed=None, pace_core=None, pace_calibration=None, ledger=None):
        if arm not in ARMS or layout not in ('fte6', 'diffusion16') or not isinstance(source_id, str) or not source_id:
            raise ValueError('An A03 arm, source identity and native layout are required')
        seeds = [policy_seed, *[seed for seed in (shadow_seed, lag_seed) if seed is not None]]
        if any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError('Policy, shadow and lag seeds must be explicit nonnegative integers')
        if arm == 'H6_shadow':
            if (shadow_seed is None or not isinstance(shadow_controls, (tuple, range))
                    or not shadow_controls or any(type(control) is not int or control < 0 for control in shadow_controls)
                    or any(left >= right for left, right in zip(shadow_controls, shadow_controls[1:]))):
                raise ValueError('H6_shadow requires an explicit increasing shadow schedule and seed')
        elif shadow_seed is not None or shadow_controls is not None:
            raise ValueError('Only H6_shadow accepts shadow configuration')
        if (arm == 'RDE') != (lag_seed is not None):
            raise ValueError('Only RDE requires an explicit lag seed')
        if arm == 'PACE':
            if (not callable(getattr(pace_core, 'select_horizon', None))
                    or not callable(getattr(pace_core, 'PaceConfig', None))
                    or not isinstance(pace_calibration, Calibration)):
                raise ValueError('PACE requires the author core and an explicit training calibration')
        elif pace_core is not None or pace_calibration is not None:
            raise ValueError('Only PACE accepts author core and calibration')

        self.arm, self.source_id, self.layout = arm, source_id, layout
        self.ledger = CounterLedger() if ledger is None else ledger
        self._active_rng = np.random.default_rng(np.random.SeedSequence(policy_seed, spawn_key=(1,)))
        self._shadow_rng = (np.random.default_rng(np.random.SeedSequence(shadow_seed, spawn_key=(2,)))
                            if arm == 'H6_shadow' else None)
        self._shadow_controls = frozenset(shadow_controls or ())
        self._rde = RandomDelay(lag_seed=lag_seed, policy_seed=policy_seed) if arm == 'RDE' else None
        self._pace_core, self._pace_calibration = pace_core, pace_calibration
        self._pace_schedule = None
        self._bank = PlanBank()
        self._te_plans: deque[RecordedProposal] = deque(maxlen=HORIZON)
        self._active_plan = None
        self._previous = None
        self._control = self._next_query = 0
        self._pending = None
        self._failed = False

    def queries_due(self, window: ObservationWindow) -> tuple[QueryKind, ...]:
        """Preview query kinds in execution order without advancing any state."""
        if self._failed:
            raise RuntimeError('A failed decision ended the episode')
        if self._pending is not None:
            raise RuntimeError('The previous physical decision has not been acknowledged')
        control = window.current.control
        if control != self._control or (self._previous is not None and window.previous != self._previous):
            raise ValueError('Expected the next chronological window with the original shared frame')
        if control > self._next_query:
            raise RuntimeError('A scheduled active query was skipped')
        due: list[QueryKind] = ['active'] if control == self._next_query else []
        if control in self._shadow_controls:
            due.append('shadow')
        return tuple(due)

    def _query(self, window, predict, *, shadow=False):
        control = window.current.control
        rng = self._shadow_rng if shadow else self._active_rng
        return query_proposal(lambda frames: predict(frames, rng), window, self.ledger,
            layout=self.layout, source_id=self.source_id,
            plan_id=f'{self.arm}:{control}' + (':shadow' if shadow else ''),
            available_at=control, shadow=shadow)

    @staticmethod
    def _record(proposal):
        plan = proposal.plan
        return Query(plan.source_id, plan.queried_at, plan.available_at, plan.queried_at,
                     proposal.observation_sha256, proposal.raw_actions, plan.actions, proposal.shadow)

    def _ensemble(self, control):
        numerator = np.zeros(2, dtype=np.float64)
        denominator = 0.0
        terms = []
        newest = self._te_plans[-1].plan.queried_at
        for proposal in self._te_plans:
            plan = proposal.plan
            if plan.legal_at(control):
                lane = plan.lane_at(control)
                weight = math.exp(-TE_COEFFICIENT * (newest-plan.queried_at))
                numerator += weight * np.asarray(plan.actions[lane], dtype=np.float64)
                denominator += weight
                terms.append((proposal, lane, weight))
        if denominator <= 0:
            raise ValueError('No legal same-control plan for temporal ensembling')
        action = tuple((numerator / denominator).tolist())
        contributions = tuple(Contribution(item.plan.plan_id, item.plan.source_id, item.plan.queried_at,
                               lane, item.raw_start_lane+lane, weight/denominator) for item, lane, weight in terms)
        return action, contributions

    def decide(self, window: ObservationWindow, predict) -> Decision:
        due = self.queries_due(window)
        control = window.current.control
        self._failed = True  # A partially charged inference cannot be replayed.
        if self._rde is not None:
            sample = self._rde.step(window, predict, self.ledger, layout=self.layout, source_id=self.source_id)
            self._next_query = control+1
            decision = Decision(control, sample.action,
                (Query(sample.source_id, sample.query_control, sample.available_control, sample.input_control,
                       sample.input_window_sha256, sample.raw_actions, sample.served_actions, False, sample.lag),),
                (Contribution(f'rde-query-{control}', sample.source_id, sample.input_control,
                              sample.served_lane, sample.raw_lane, 1.0),),
                'RANDOM_DELAY_ALIGNED', False, self._next_query, None)
        else:
            decision = self._decide_plan(window, predict, due)
        self._pending = decision
        self._previous = window.current
        self._failed = False
        return decision

    def _decide_plan(self, window, predict, due):
        control = window.current.control
        proposal = None
        records = []
        if 'active' in due:
            proposal = self._query(window, predict)
            records.append(self._record(proposal))
            if self.arm == 'TE':
                self._te_plans.append(proposal)
            else:
                # Non-ensemble arms only need the previously active plan and the new one.
                previous = self._bank.get(self._active_plan)
                self._bank = PlanBank()
                if previous is not None:
                    self._bank.add(previous)
                self._bank.add(proposal.plan)
            if self.arm == 'PACE':
                self._pace_schedule = schedule(self._pace_core, proposal.plan, self._pace_calibration)
                self._next_query = self._pace_schedule.next_query_at
            else:
                self._next_query = control + (HORIZON if self.arm in ('H6', 'H6_shadow') else 1)
        if 'shadow' in due:
            records.append(self._record(self._query(window, predict, shadow=True)))
        if self.arm == 'TE':
            action, contributions = self._ensemble(control)
            return Decision(control, action, tuple(records), contributions, 'TEMPORAL_ENSEMBLE_ALIGNED',
                            False, self._next_query, None)
        selected = self._bank.resolve(old_plan_id=self._active_plan,
            new_plan_id=proposal.plan.plan_id if proposal else None, control=control,
            adoption=AdoptionAction.REPLACE if proposal else AdoptionAction.CONTINUE)
        self._active_plan = selected.plan.plan_id
        raw_lane = selected.lane + (1 if self.layout == 'diffusion16' else 0)
        contributions = (Contribution(selected.plan.plan_id, selected.plan.source_id,
                                      selected.plan.queried_at, selected.lane, raw_lane, 1.0),)
        return Decision(control, selected.action, tuple(records), contributions, selected.reason,
                        selected.reason == 'FORCED_NO_LEGAL_OLD', self._next_query, self._pace_schedule)

    def acknowledge(self, control: int) -> None:
        """Commit one executed control after the caller verifies native step return."""
        if type(control) is not int or self._pending is None or self._pending.control != control:
            raise ValueError('No matching pending physical decision')
        self.ledger.record_control()
        self._control += 1
        self._pending = None
