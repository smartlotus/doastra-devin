"""PushT adaptation of the pinned author PACE selector.

Calibration uses previously recorded training command targets. The two XY
coordinates describe one end-effector group, and speed is in metres/second.
The adapter requires an explicit calibration identity and keeps the author
valley index convention. It does not establish baseline qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from .interface import PlanSpec


PACE_REVISION = "5d0f4a92415f8899963cba7f0f929f1b9c5f75db"
CONTROL_HZ = 10.0
HORIZON = 6
XY_GROUP = (slice(0, 2),)


def config(core):
    # With six targets there are five speeds. A spacing of ten disables
    # every valley in the author implementation. Use two control intervals.
    return core.PaceConfig(fps=CONTROL_HZ, min_distance=2,
                           smoothing_window=5, polynomial_order=3)


@dataclass(frozen=True, slots=True)
class Calibration:
    manifest_sha256: str
    threshold_m_per_s: float
    episodes_analyzed: int
    segments_analyzed: int

    def __post_init__(self):
        if (not re.fullmatch(r"[a-f0-9]{64}", self.manifest_sha256)
                or not np.isfinite(self.threshold_m_per_s) or self.threshold_m_per_s <= 0
                or self.episodes_analyzed < 1 or self.segments_analyzed < 1):
            raise ValueError("PACE requires a positive threshold from a frozen training calibration")


def calibrate_training_commands(core, calibration, episodes, manifest_sha256):
    """Run author calibration on verified train-only ordered command arrays.

    The caller binds the original file hashes, physical roots and train split
    before opening the arrays. Strip only the collector's terminal pseudo-row.
    """
    def commands():
        for split, targets in episodes:
            targets = np.asarray(targets)
            if (split != "train" or targets.ndim != 2 or targets.shape[1] != 2
                    or targets.dtype != np.float32 or not np.isfinite(targets).all()):
                raise ValueError("PACE calibration requires finite float32 train-only XY command trajectories")
            yield targets
    stats = calibration.calibrate(commands(), config=config(core), percentile=5.0, arms=XY_GROUP)
    return Calibration(manifest_sha256, stats["threshold"], stats["num_episodes_analyzed"],
                       stats["num_segments_analyzed"]), stats


@dataclass(frozen=True, slots=True)
class Schedule:
    plan_id: str
    queried_at: int
    execute_controls: int
    next_query_at: int
    fallback_h6: bool
    calibration_sha256: str


def schedule(core, plan: PlanSpec, calibration: Calibration) -> Schedule:
    if len(plan.actions) != HORIZON or plan.available_at != plan.queried_at:
        raise ValueError("PushT PACE requires a synchronous six-target proposal")
    selected = core.select_horizon(np.asarray(plan.actions, dtype=np.float64),
                                   calibration.threshold_m_per_s, max_horizon=HORIZON,
                                   config=config(core), arms=XY_GROUP)
    if type(selected) is not int or not 1 <= selected <= HORIZON:
        raise ValueError("Invalid author PACE prefix length")
    return Schedule(plan.plan_id, plan.queried_at, selected, plan.queried_at + selected,
                    selected == HORIZON, calibration.manifest_sha256)
