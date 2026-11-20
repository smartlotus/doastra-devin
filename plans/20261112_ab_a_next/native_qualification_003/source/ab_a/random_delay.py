"""PushT adaptation of simulation RDE from arXiv:2608.02547v1, §5.

At startup, restrict the uniform draw to available windows. The reset window
repeats the reset frame under the existing PushT observation contract.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .ledger import CounterLedger
from .proposals import ObservationWindow, query_proposal


@dataclass(frozen=True, slots=True)
class RandomDelayStep:
    """One synchronous query and the physical XY target it selects."""

    query_control: int
    available_control: int
    input_control: int
    input_window_sha256: str
    lag: int
    served_lane: int
    raw_lane: int
    action: tuple[float, float]
    raw_actions: tuple[tuple[float, float], ...]
    served_actions: tuple[tuple[float, float], ...]
    source_id: str


class RandomDelay:
    """One episode's observation history and independent random streams.

    Supply consecutive windows from reset. The predictor must make a fresh
    call and use the supplied policy RNG if sampling. The runner owns durable
    query reservations and the native action envelope check before execution.
    """

    def __init__(self, *, lag_seed: int, policy_seed: int, depth: int = 6, horizon: int = 6):
        if type(depth) is not int or type(horizon) is not int or not 1 <= depth <= horizon <= 6:
            raise ValueError("Expected 1 <= depth <= horizon <= six served lanes")
        self._depth = depth
        self._horizon = horizon
        self._history: deque[ObservationWindow] = deque(maxlen=depth)
        self._lag_rng = np.random.default_rng(np.random.SeedSequence(lag_seed, spawn_key=(0,)))
        self._policy_rng = np.random.default_rng(np.random.SeedSequence(policy_seed, spawn_key=(1,)))
        self._failed = False

    def step(
        self,
        window: ObservationWindow,
        predict: Callable[[list[dict], np.random.Generator], object],
        ledger: CounterLedger,
        *,
        layout: Literal["fte6", "diffusion16"],
        source_id: str,
    ) -> RandomDelayStep:
        if self._failed:
            raise RuntimeError("A failed query ended this RDE episode")
        control = window.current.control
        if self._history:
            if window.previous != self._history[-1].current or control != self._history[-1].current.control + 1:
                raise ValueError("RDE requires consecutive windows with the original shared frame")
        elif control != 0:
            raise ValueError("RDE history must start at reset")

        self._history.append(window)
        lag = int(self._lag_rng.integers(len(self._history)))
        delayed = self._history[-1-lag]
        anchor = delayed.current.control
        self._failed = True
        proposal = query_proposal(
            lambda frames: predict(frames, self._policy_rng),
            delayed,
            ledger,
            layout=layout,
            source_id=source_id,
            plan_id=f"rde-query-{control}",
            available_at=control,
        )
        served = proposal.plan.actions[:self._horizon]
        lane = proposal.plan.lane_at(control)
        if lane != lag or lane >= len(served):
            raise ValueError("RDE action lane does not target the current control")
        self._failed = False
        return RandomDelayStep(
            query_control=control,
            available_control=control,
            input_control=anchor,
            input_window_sha256=proposal.observation_sha256,
            lag=lag,
            served_lane=lane,
            raw_lane=proposal.raw_start_lane+lane,
            action=served[lane],
            raw_actions=proposal.raw_actions,
            served_actions=served,
            source_id=source_id,
        )
