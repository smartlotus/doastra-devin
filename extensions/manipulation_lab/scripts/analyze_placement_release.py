"""Offline terminal-behaviour segmentation of the completed P02 traces.

Re-derives every SuccessTracker predicate from raw truth arrays and cross-checks the
re-derived outcome against the recorded complete_success, so a wrong instrument fails here.
Reads existing traces only; it starts no episode and writes no run state.
"""
import json
import math
from pathlib import Path
import numpy as np

from manipulation_lab.storage import ROOT, PROJECT, read_json

OPERATION = ROOT / '.runtime/control/operations/20261010_140459_placement_4e85dc1b'
OUTPUT = PROJECT / 'reports/cubeplace_placement_20261010/RELEASE_TRACE_SEGMENTATION.json'


def segments(trace, spec):
    """Return the per-step predicate table plus the longest consecutive ready run."""
    n = len(trace['phase'])
    stop = n + 1
    obj = np.asarray(trace['object_pose'][:stop, :3], dtype=float)
    goal = np.asarray(trace['goal_pose'][:stop, :3], dtype=float)
    ee = np.asarray(trace['ee_pose'][:stop, :3], dtype=float)
    half = spec['cube_half_size']
    grasped = np.asarray(trace['fixed_contact'][:stop]) & np.asarray(trace['moving_contact'][:stop])
    elevated = obj[:, 2] >= half + spec['lift_height']
    table = np.asarray(trace['table_contact'][:stop])
    lifted_any = np.logical_or.accumulate(grasped & elevated & ~table)
    planar = np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1) <= spec['place_tolerance']
    supported = table & (np.abs(obj[:, 2] - half) < 0.004)
    released = np.asarray(trace['jaw_open'][:stop]) & ~grasped
    retreat = np.linalg.norm(obj - ee, axis=1) >= spec['retreat_distance']
    stable = ((np.asarray(trace['linear_speed'][:stop]) <= spec['max_linear_speed'])
              & (np.asarray(trace['angular_speed'][:stop]) <= spec['max_angular_speed']))
    ready = lifted_any & planar & supported & released & retreat & stable
    need = math.ceil(spec['stable_seconds'] * spec['control_hz'])
    best = run = 0
    for flag in ready:
        run = run + 1 if flag else 0
        best = max(best, run)
    final = [name for name, flag in (('lifted', lifted_any[-1]), ('planar', planar[-1]), ('supported', supported[-1]),
                                     ('released', released[-1]), ('retreat', retreat[-1]), ('stable', stable[-1])) if not flag]
    gap_mm = float(np.linalg.norm(obj[-1, :2] - goal[-1, :2]) * 1000)
    retreat_mm = float(np.linalg.norm(obj[-1] - ee[-1]) * 1000)
    return {'recorded_steps': int(n), 'ready_need': int(need), 'longest_ready_run': int(best),
            'ready_at_end': bool(ready[-1]), 'blocking_at_end': final,
            'object_goal_xy_final_mm': round(gap_mm, 2), 'object_ee_final_mm': round(retreat_mm, 2),
            'object_goal_xy_best_mm': round(float(np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1).min() * 1000), 2),
            'retreat_ever': bool(retreat.any()), 'released_after_lift': bool((released & lifted_any).any()),
            'success_rederived': bool(best >= need)}


def main():
    plan = read_json(OPERATION / 'request.json')['plan']
    spec = plan['task_spec']
    behaviour = read_json(OPERATION / 'results/BEHAVIOR.json')
    rows = []
    disagreements = []
    for unit, block in sorted(behaviour.items()):
        for episode in block['episodes']:
            trace = np.load(Path(episode['trace_path']), allow_pickle=True)
            derived = segments(trace, spec)
            recorded = bool(episode['complete_success'])
            if derived['success_rederived'] != recorded:
                disagreements.append({'unit': unit, 'seed': episode['seed'],
                                      'recorded': recorded, 'rederived': derived['success_rederived']})
            rows.append({'unit': unit, 'seed': episode['seed'], 'recorded_success': recorded,
                         'termination': episode['termination'], **derived})
    # Per-condition summary of the residual break for episodes that lifted but did not finish.
    summary = {}
    for row in rows:
        condition = row['unit'].rsplit('_', 1)[-1]
        bucket = summary.setdefault(condition, {'episodes': 0, 'success': 0, 'lifted_no_success': 0,
                                                'blocking_at_end': {}, 'max_ready_run_when_blocked': 0})
        bucket['episodes'] += 1
        bucket['success'] += int(row['recorded_success'])
        if row['recorded_success']:
            continue
        if not row['blocking_at_end'] or 'lifted' in row['blocking_at_end']:
            continue
        bucket['lifted_no_success'] += 1
        for name in row['blocking_at_end']:
            bucket['blocking_at_end'][name] = bucket['blocking_at_end'].get(name, 0) + 1
        bucket['max_ready_run_when_blocked'] = max(bucket['max_ready_run_when_blocked'], row['longest_ready_run'])
    result = {'schema': 'cubeplace-release-trace-segmentation-v1', 'protocol': plan['protocol'],
              'operation': str(OPERATION), 'episodes_analysed': len(rows), 'new_episodes_started': 0,
              'recorded_vs_rederived_disagreements': disagreements, 'summary_by_condition': summary,
              'episodes': rows,
              'scope': 'Re-derived from raw truth arrays in existing trace.npz; independent of the evaluation tracker. '
                       'No episode was started and no run state was written.'}
    if disagreements:
        raise ValueError('re-derived success disagrees with the recorded outcome; instrument is not trustworthy')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding='utf-8')
    print(json.dumps({'episodes_analysed': len(rows), 'disagreements': 0,
                      'by_condition': {k: {kk: vv for kk, vv in v.items() if kk != 'max_ready_run_when_blocked'}
                                       for k, v in summary.items()}}, ensure_ascii=False, indent=2))
    print('written: ' + str(OUTPUT))


if __name__ == '__main__':
    main()
