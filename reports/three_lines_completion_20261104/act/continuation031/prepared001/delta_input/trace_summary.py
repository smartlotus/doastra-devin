"""Recompute compact ACT pose metrics from the original per-episode records."""

import hashlib
import json
import math
from pathlib import Path


def summarize_episode(result, trajectory):
    states = trajectory['states']
    assert len(states) == result['steps'] + 1 and len(trajectory['actions']) == result['steps']
    for state in states:
        delta = state['block_yaw'] - state['target_yaw']
        yaw = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))
        assert math.isclose(state['dxy'], math.dist(state['block_xy'], state['target_xy']), abs_tol=1e-12)
        assert math.isclose(state['yaw_error_deg'], yaw, abs_tol=1e-10)
    first_hit = next((i for i, state in enumerate(states)
                      if state['dxy'] <= .015 and state['yaw_error_deg'] <= 5), None)
    if result['outcome'] == 'INVALID_INITIAL':
        assert first_hit == 0 and not result['success'] and result['steps'] == 0
    else:
        assert result['success'] == (first_hit is not None)
    minimum = min(states, key=lambda state: state['dxy'])
    return dict(id=result['id'], success=result['success'], outcome=result['outcome'],
                controls=result['steps'], queries=result['counters']['query_entered'],
                min_dxy_mm=1000 * minimum['dxy'], yaw_at_min_dxy_deg=minimum['yaw_error_deg'],
                final_dxy_mm=1000 * states[-1]['dxy'], final_yaw_deg=states[-1]['yaw_error_deg'],
                position_ever=minimum['dxy'] <= .015,
                orientation_ever=any(s['yaw_error_deg'] <= 5 for s in states), first_joint_hit=first_hit)


def summarize_committed(output: Path):
    work = output / 'formal_work'
    terminal = json.loads((work / 'WORKER_TERMINAL.json').read_bytes())
    rows = []
    for commit in terminal['native_local_commits']:
        unit = commit['unit']
        key = hashlib.sha256(json.dumps(unit, sort_keys=True, allow_nan=False).encode()).hexdigest()
        episode = work / 'evaluation' / 'episodes' / key
        values = []
        for name in ('RESULT.json', 'TRAJECTORY.json'):
            content = (episode / name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == commit['files'][name], (unit, name)
            values.append(json.loads(content))
        result, trajectory = values
        assert result['id'] == unit and result['success'] == commit['row']['success']
        rows.append(summarize_episode(result, trajectory))
    return rows
