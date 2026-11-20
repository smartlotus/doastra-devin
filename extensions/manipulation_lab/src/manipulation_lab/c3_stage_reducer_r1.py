"""Pure saved-array reducer. No verification, reports, models or native calls."""
import math
import numpy as np
from .specs import SuccessTracker, Truth


def reduce_stages(trace, spec):
    """Keep ever-observed predicates separate from ordered full-task evidence.

    Frame zero is reset evidence. As in the task runner, success accumulation
    begins with the first accepted control, not the reset image.
    """
    arrays = {name:np.asarray(trace[name]) for name in Truth.__dataclass_fields__}
    n = len(arrays['object_pose'])
    if n < 1 or any(len(a) != n or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Aligned finite saved Truth arrays required')
    for name in ('object_pose','goal_pose','ee_pose'):
        if arrays[name].ndim != 2 or arrays[name].shape[1] < 3:
            raise ValueError('Pose must contain xyz')
    for name in ('linear_speed','angular_speed','fixed_contact','moving_contact','table_contact','jaw_open'):
        if arrays[name].shape != (n,):
            raise ValueError('Expected scalar Truth field')
    if (arrays['linear_speed'] < 0).any() or (arrays['angular_speed'] < 0).any():
        raise ValueError('Speeds must be nonnegative')
    for name in ('fixed_contact','moving_contact','table_contact','jaw_open'):
        if not np.isin(arrays[name], [0,1]).all():
            raise ValueError('Contact/open flags must be boolean')
    obj, goal, ee = (arrays[k][:,:3] for k in ('object_pose','goal_pose','ee_pose'))
    both = arrays['fixed_contact'].astype(bool) & arrays['moving_contact'].astype(bool)
    planar = np.linalg.norm(obj[:,:2]-goal[:,:2], axis=1) <= spec.place_tolerance
    supported = arrays['table_contact'].astype(bool) & (np.abs(obj[:,2]-spec.cube_half_size) < .004)
    released = arrays['jaw_open'].astype(bool) & ~arrays['fixed_contact'].astype(bool) & ~arrays['moving_contact'].astype(bool)
    retreat = np.linalg.norm(obj-ee, axis=1) >= spec.retreat_distance
    stable = (arrays['linear_speed'] <= spec.max_linear_speed) & (arrays['angular_speed'] <= spec.max_angular_speed)
    tracker = SuccessTracker(spec)
    first_lift = first_ready = first_success = None
    ready_count, max_streak = 0, 0
    for i in range(1, n):
        truth = Truth(**{k:tuple(v[i]) if v.ndim > 1 else v[i].item() for k,v in arrays.items()})
        success = tracker.update(truth)
        if tracker.lifted and first_lift is None:
            first_lift = i
        if tracker.stable_steps:
            ready_count += 1
            max_streak = max(max_streak, tracker.stable_steps)
            if first_ready is None:
                first_ready = i
        if success and first_success is None:
            first_success = i
    return dict(schema='c3-saved-stage-reducer-r1', task=spec.task, frames=n,
                ever_observed=dict(two_jaw_contact=bool(both.any()), object_near_goal=bool(planar.any()),
                    supported_at_goal=bool((planar & supported).any()),
                    released_supported_at_goal=bool((planar & supported & released).any()),
                    retreated_at_released_goal=bool((planar & supported & released & retreat).any()),
                    stable_at_released_goal=bool((planar & supported & released & retreat & stable).any())),
                ordered_task=dict(first_lift_control=first_lift, first_full_ready_control=first_ready,
                    first_success_control=first_success, full_ready_controls=ready_count, max_ready_streak=max_streak,
                    required_stable_controls=math.ceil(spec.stable_seconds*spec.control_hz), success=first_success is not None))
