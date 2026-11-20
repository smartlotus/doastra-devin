"""Fixed +5-query stationary hold at original lift-to-transport transition.

Compatible with ScriptedExpert.action(truth, control_target) and .phase. No env,
model, controller, success-tracker or storage imports; the original owner calls
this instead of the original factory only in a separately bound new experiment.
"""
from dataclasses import asdict
import hashlib
from pathlib import Path
import numpy as np
from .original_teacher import ScriptedExpert
from .task_spec import TaskSpec

ORIGINAL_SHA='86bb48544a72cd4ce76564fd9b704de6c4c51bc899b836be7832717cc1105238'
SPEC_SHA='2046ab26ef46c4034c7f8ad073a99faa48916fa6370cf01ae68a61e9ab993e57'
HOLD_TICKS=5


def verify_sources():
    here=Path(__file__).parent
    for name,digest in [('original_teacher.py',ORIGINAL_SHA),('task_spec.py',SPEC_SHA)]:
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('FROZEN_SOURCE_DRIFT:'+name)


class StationaryHoldExpert:
    def __init__(self,spec):
        verify_sources()
        if asdict(spec)!=asdict(TaskSpec()):
            raise ValueError('Original cube_place TaskSpec required without changes')
        self.spec=spec
        self.original=ScriptedExpert(spec)
        self.hold_remaining=0
        self.hold_inserted=False
        self.hold_queries=0

    @property
    def phase(self):
        return 'b2_stationary_hold5' if self.hold_remaining else self.original.phase

    @property
    def ticks(self):
        return self.hold_queries if self.hold_remaining else self.original.ticks

    def action(self,truth,control_target):
        target=np.asarray(control_target)
        if target.shape!=(3,) or not np.isfinite(target).all():
            raise ValueError('Finite three-coordinate original control target required')
        if self.hold_remaining:
            # Keep the last accepted command target exactly; do not track object
            # truth, speed, contact or the diagnostic and do not reset base ticks.
            self.hold_remaining-=1
            self.hold_queries+=1
            return np.array([0.,0.,0.,1.])
        before=self.original.phase
        action=self.original.action(truth,control_target)
        if before=='lift' and self.original.phase=='transport':
            if self.hold_inserted:
                raise ValueError('Only one original lift-to-transport insertion allowed')
            self.hold_inserted=True
            self.hold_remaining=HOLD_TICKS
        return action


def create_teacher(arm,spec=None):
    verify_sources()
    spec=spec or TaskSpec()
    if asdict(spec)!=asdict(TaskSpec()):
        raise ValueError('Unchanged original TaskSpec required')
    if arm=='original_place':return ScriptedExpert(spec)
    if arm=='stationary_hold5':return StationaryHoldExpert(spec)
    raise ValueError('Only the two frozen arms are supported')
