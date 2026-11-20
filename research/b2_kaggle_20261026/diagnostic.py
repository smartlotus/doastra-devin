"""Pure accepted-state adaptation to unchanged B2 predicates; no native calls.

Only a future source-bound CPU analysis may call this on new scientific data.
The current development delivery exercises synthetic arrays only.
"""
import hashlib
import math
from pathlib import Path
try:
    from . import predicate_core as core
except ImportError:
    import predicate_core as core

CORE_SHA = '5c69062ed5cd658bcec8b8f35d9a28f2234ab727943539c1b80850841bf56d64'


def diagnose(arrays, episode, task_spec):
    if hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest() != CORE_SHA:
        raise ValueError('FROZEN_PREDICATE_DRIFT')
    n = episode['accepted_controls']
    if episode.get('source') != 'student' or episode.get('split') not in ('development', 'confirmation'):
        raise ValueError('ACTUAL_STUDENT_SPLIT_REQUIRED')
    if type(n) is not int or not 0 <= n <= task_spec['max_steps']:
        raise ValueError('ACCEPTED_COUNT')
    rejected = int(episode.get('rejected') is not None)
    if episode.get('step_attempts') != n + rejected or episode.get('student_selects') != n + rejected:
        raise ValueError('REJECTED_CANDIDATE_NOT_ACCEPTED')
    actions = arrays.get('action')
    if actions is None or len(actions) != n or any(len(a) != 4 for a in actions):
        raise ValueError('N_ACTIONS_REQUIRED_NOT_LOSS_OR_WEIGHTS')
    for action in actions:
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in action):
            raise ValueError('ACTION_FINITE')
    raw_time = arrays.get('time')
    if raw_time is None or len(raw_time) != n + 1:
        return core.unknown('N_ACTIONS_REQUIRE_N_PLUS_ONE_STATES', n)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_time):
        return core.unknown('INVALID_OR_NON_ORIGINAL_TIME', n)
    elapsed = [v - raw_time[0] for v in raw_time]
    if any(abs(v - i/task_spec['control_hz']) > 1e-9 for i, v in enumerate(elapsed)):
        return core.unknown('INVALID_OR_NON_ORIGINAL_TIME', n)
    # Validated accepted-clock lattice, without interpolation of states/actions.
    view = {k: arrays[k] for k in core.FIELDS if k in arrays}
    view['time'] = [i/task_spec['control_hz'] for i in range(n + 1)]
    result = core.predicates(view, n, task_spec)
    if result['status'] == 'VALID' and result['full_success'] != episode['full_success']:
        raise ValueError('PARENT_SUCCESS_DISAGREEMENT')
    result['raw_time_origin'] = raw_time[0]
    result['source_kind'] = 'parent_diagnostic'
    result['split'] = episode['split']
    return result
