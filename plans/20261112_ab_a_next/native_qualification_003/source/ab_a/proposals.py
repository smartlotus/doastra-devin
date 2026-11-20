"""Adapt native PushT observations and policy chunks for the A02 controller."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable, Literal, Mapping

import numpy as np

from .interface import PlanSpec
from .ledger import CounterLedger

CAMERAS = ("cam_top", "cam_side")
JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")


@dataclass(frozen=True, slots=True)
class PolicyFrame:
    control: int
    rgb: tuple[bytes, bytes]
    joints: tuple[float, ...]

    @classmethod
    def capture(cls, control: int, observation: Mapping[str, object]) -> PolicyFrame:
        if type(control) is not int or control < 0:
            raise ValueError("Expected a nonnegative physical control index")
        images = []
        for name in CAMERAS:
            image = np.asarray(observation[name])
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError(f"{name} must contain 224×224 RGB uint8 pixels")
            images.append(image.tobytes(order="C"))
        joints = tuple(float(observation[name]) for name in JOINTS)
        if not all(math.isfinite(value) for value in joints):
            raise ValueError("Nonfinite joint observation")
        return cls(control, (images[0], images[1]), joints)

    def model_observation(self) -> dict:
        images = {
            name: np.frombuffer(data, dtype=np.uint8).reshape(224, 224, 3).copy()
            for name, data in zip(CAMERAS, self.rgb, strict=True)
        }
        return images | dict(zip(JOINTS, self.joints, strict=True))


@dataclass(frozen=True, slots=True)
class ObservationWindow:
    previous: PolicyFrame
    current: PolicyFrame

    def __post_init__(self) -> None:
        if self.current.control == 0:
            if self.previous != self.current:
                raise ValueError("The reset window must duplicate the first observation")
        elif self.current.control < 0 or self.previous.control != self.current.control - 1:
            raise ValueError("Expected adjacent observations or duplicated reset frame")

    @property
    def observation_sha256(self) -> str:
        digest = hashlib.sha256()
        for frame in (self.previous, self.current):
            digest.update(str(frame.control).encode("ascii") + b":")
            for image in frame.rgb:
                digest.update(image)
            digest.update(np.asarray(frame.joints, dtype="<f8").tobytes())
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class RecordedProposal:
    plan: PlanSpec
    raw_actions: tuple[tuple[float, float], ...]
    raw_start_lane: int
    observation_sha256: str
    shadow: bool


def query_proposal(
    predict: Callable[[list[dict]], object],
    window: ObservationWindow,
    ledger: CounterLedger,
    *,
    layout: Literal["fte6", "diffusion16"],
    source_id: str,
    plan_id: str,
    available_at: int,
    shadow: bool = False,
) -> RecordedProposal:
    """Charge one call and record a proposal. Only the controller can adopt it."""
    control = window.current.control
    if not source_id or not plan_id or type(available_at) is not int or available_at < control:
        raise ValueError("Invalid proposal identity or availability")
    if layout == "fte6":
        size, start = 6, 0
    elif layout == "diffusion16":
        size, start = 16, 1
    else:
        raise ValueError("Unknown native chunk layout")

    ledger.record_query(shadow=shadow)
    frames = [frame.model_observation() for frame in (window.previous, window.current)]
    raw = np.asarray(predict(frames))
    if raw.shape != (size, 2) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        ledger.record_invalid()
        raise ValueError(f"{layout} must return {size} finite float32 absolute XY actions")
    actions = tuple((float(row[0]), float(row[1])) for row in raw)
    plan = PlanSpec(plan_id, control, available_at, actions[start:start + 6], source_id)
    return RecordedProposal(plan, actions, start, window.observation_sha256, shadow)
