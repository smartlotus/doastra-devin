"""Closed-form LR schedule and the scheduler tuple persisted in a v2 checkpoint.

The formula is the one frozen in CONTRACT_5000.json:
    u=1..25     lr = 2.5e-5 * u / 25
    u=26..5000  lr = 2.5e-6 + 0.5*(2.5e-5-2.5e-6)*(1+cos(pi*(u-25)/4975))
There is no torch scheduler object; the persisted state is the tuple below, exactly
as the contract requires (total, next update, next lr, warmup, horizon, min, max, id).
"""
from __future__ import annotations

import math


class CosineScheduler:
    def __init__(self, *, total_updates, warmup_updates, lr_max, lr_min,
                 formula='cosine_warmup25_decay4975_v1'):
        if type(total_updates) is not int or total_updates <= 0:
            raise ValueError('total_updates must be a positive integer')
        if type(warmup_updates) is not int or not 1 <= warmup_updates < total_updates:
            raise ValueError('warmup_updates must be positive and below the horizon')
        if not (0 < lr_min < lr_max) or not math.isfinite(lr_max):
            raise ValueError('Invalid LR bounds')
        self.total_updates = total_updates
        self.warmup_updates = warmup_updates
        self.decay_horizon = total_updates
        self.lr_max = float(lr_max)
        self.lr_min = float(lr_min)
        self.formula = formula

    @classmethod
    def from_gate(cls, gate):
        return cls(total_updates=gate.updates, warmup_updates=gate.warmup_updates,
                   lr_max=gate.lr_max, lr_min=gate.lr_min)

    def lr(self, update):
        if type(update) is not int or not 1 <= update <= self.total_updates:
            raise ValueError('One-based update in 1..' + str(self.total_updates) + ' required')
        if update <= self.warmup_updates:
            return self.lr_max * update / self.warmup_updates
        span = self.decay_horizon - self.warmup_updates
        return self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (
            1 + math.cos(math.pi * (update - self.warmup_updates) / span))

    def state(self, step):
        if type(step) is not int or not 0 <= step <= self.total_updates:
            raise ValueError('Checkpoint step outside the update budget')
        return dict(total_updates=self.total_updates, next_update=step + 1,
                    next_lr=self.lr(step + 1) if step < self.total_updates else None,
                    warmup_updates=self.warmup_updates, decay_horizon=self.decay_horizon,
                    lr_max=self.lr_max, lr_min=self.lr_min, formula=self.formula)

    def validate_state(self, state, step):
        expected = self.state(step)
        if state != expected:
            raise ValueError('Scheduler tuple differs at step ' + str(step)
                             + ': expected ' + repr(expected) + ', got ' + repr(state))
        return state


def evaluation_caps(gate, evaluation_steps):
    """Caps for the fixed validation episodes at the given schedule points.

    Computed from the contract's per-episode limits and the actual schedule, with
    one prefix (6 controls) of headroom.  The contract's prose cost model was written
    for nine evaluations; the schedule itself lists eight, so the computed caps are
    recorded rather than copied.
    """
    steps = tuple(int(step) for step in evaluation_steps)
    per_eval = len(gate.roots) * len(gate.conditions)
    episodes = per_eval * len(steps)
    controls = per_eval * len(steps) * gate.max_controls + 6
    physics = 50 * controls
    return dict(
        evaluation_schedule=list(steps), episodes_total=episodes,
        model_constructors=1, data_constructors=2, renderer_constructors=1,
        evaluation_resets=episodes + 1, forward_calls=episodes * gate.max_queries + 1,
        renders=episodes * (2 + 2 * gate.max_controls),
        live_controls=controls, live_physics=physics,
        declared_by_contract=dict(episodes=108, controls=108000, physics=5400000,
                                  queries=18036, resets=108, renders=216216),
        note='computed from the actual schedule; the contract prose counted nine evaluations')
