"""Versioned, simulator-independent task and outcome contracts."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class TaskSpec:
    task: str = "cube_place"
    version: str = "so100-v1-dev"
    control_hz: int = 10
    max_steps: int = 240
    image_size: int = 128
    cube_half_size: float = 0.012
    cube_mass: float = 0.02
    max_delta: float = 0.008
    lift_height: float = 0.03
    place_tolerance: float = 0.018
    stable_seconds: float = 0.5
    max_linear_speed: float = 0.025
    max_angular_speed: float = 0.5
    retreat_distance: float = 0.045

    def __post_init__(self):
        if self.task not in ("cube_lift", "cube_place"):
            raise ValueError("Only cube_lift and cube_place are implemented")
        for name in ("control_hz", "max_steps", "image_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(name)
        if self.control_hz != 10 or not 1 <= self.max_steps <= 400:
            raise ValueError("Development protocol: 10 Hz, at most 400 steps")
        if self.image_size not in (128, 224):
            raise ValueError("image_size must be 128 or 224")
        for name, value in asdict(self).items():
            if name in ("task", "version", "control_hz", "max_steps", "image_size"):
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(name)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Truth:
    object_pose: tuple
    goal_pose: tuple
    ee_pose: tuple
    linear_speed: float
    angular_speed: float
    fixed_contact: bool
    moving_contact: bool
    table_contact: bool
    jaw_open: bool


class SuccessTracker:
    """History-dependent success; a held cube at the target is not placed."""

    def __init__(self, spec):
        self.spec = spec
        self.lifted = False
        self.stable_steps = 0
        self.success = False

    def update(self, truth):
        s = self.spec
        xyz, goal, ee = truth.object_pose[:3], truth.goal_pose[:3], truth.ee_pose[:3]
        finite = all(math.isfinite(x) for x in (*xyz, *goal, *ee,
                                                truth.linear_speed, truth.angular_speed))
        grasped = truth.fixed_contact and truth.moving_contact
        elevated = xyz[2] >= s.cube_half_size + s.lift_height
        self.lifted = bool(self.lifted or (finite and grasped and elevated and not truth.table_contact))
        stable = truth.linear_speed <= s.max_linear_speed and truth.angular_speed <= s.max_angular_speed
        if s.task == "cube_lift":
            ready = finite and self.lifted and elevated and grasped and stable
        else:
            planar = math.hypot(xyz[0] - goal[0], xyz[1] - goal[1]) <= s.place_tolerance
            supported = truth.table_contact and abs(xyz[2] - s.cube_half_size) < 0.004
            released = truth.jaw_open and not truth.fixed_contact and not truth.moving_contact
            retreat = math.dist(xyz, ee) >= s.retreat_distance
            ready = finite and self.lifted and planar and supported and released and retreat and stable
        self.stable_steps = self.stable_steps + 1 if ready else 0
        self.success = self.stable_steps >= math.ceil(s.stable_seconds * s.control_hz)
        return self.success

    def state(self):
        return {"lifted": self.lifted, "stable_steps": self.stable_steps, "success": self.success}
