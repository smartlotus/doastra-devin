"""Offline timing diagnostics from the closed cycle; no inference or simulation."""
import json
from collections import Counter

import numpy as np

from manipulation_lab.storage import ROOT, PROJECT, read_json, file_hash
from manipulation_lab.specs import TaskSpec, SuccessTracker, Truth


def main():
    models = {}
    for seed in (886101, 886102):
        for arm in ('A', 'B'):
            run = ROOT / f'runs/evaluation/cubeplace_memory_20261009_CP3_{arm}_{seed}'
            manifest = read_json(run / 'manifest.json')
            spec = TaskSpec(**manifest['identity']['spec'])
            records = []
            for job in manifest['jobs']:
                folder = run / 'episodes' / f"{job['index']:03d}"
                receipt = read_json(folder / 'episode.json')
                trace = folder / 'trace.npz'
                if file_hash(trace) != receipt['trace_sha256']:
                    raise ValueError('Closed-cycle trace changed')
                with np.load(trace, allow_pickle=False) as b:
                    actions = b['action']
                    target = np.vstack([np.zeros(3), np.cumsum(actions[:, :3], axis=0)]) * spec.max_delta + [.22, -.04, .09]
                    tracker = SuccessTracker(spec)
                    events = []
                    prior_grip = -1.
                    for t, action in enumerate(actions):
                        if t:
                            tracker.update(Truth(**{k: b[k][t] for k in Truth.__dataclass_fields__}))
                        if tracker.lifted and prior_grip > 0 and action[3] <= 0:
                            distance = float(np.linalg.norm(b['object_pose'][t, :2] - b['goal_pose'][t, :2]) * 1000)
                            query = t - t % 4
                            events.append({'action_index': t, 'queue_offset': t % 4, 'query_age_ms': (t % 4) * 100,
                                           'object_goal_distance_mm': distance,
                                           'control_goal_distance_mm': float(np.linalg.norm(target[t, :2] - b['goal_pose'][t, :2]) * 1000),
                                           'object_goal_distance_at_chunk_query_mm': float(np.linalg.norm(b['object_pose'][query, :2] - b['goal_pose'][query, :2]) * 1000),
                                           'target_motion_since_query_mm': float(np.linalg.norm(target[t] - target[query]) * 1000)})
                        prior_grip = float(action[3])
                    records.append({'seed': job['seed'], 'index': job['index'], 'success': bool(receipt['success']),
                                    'release_command_events_after_lift': events, 'trace_sha256': receipt['trace_sha256']})
            failed_events = [e for r in records if not r['success'] for e in r['release_command_events_after_lift']]
            models[f'{arm}_{seed}'] = {'episodes': records, 'failed_release_queue_offsets': dict(Counter(e['queue_offset'] for e in failed_events)),
                                     'failed_release_event_count': len(failed_events),
                                     'events_from_queued_predictions': sum(e['queue_offset'] > 0 for e in failed_events)}
    output = PROJECT / 'reports/cubeplace_horizon_20261009'
    output.mkdir(exist_ok=True)
    result = {'source_cycle': 'closed control-memory CP3', 'no_new_episodes': True, 'models': models,
              'interpretation': 'Observed command timing only; differing execution horizon still needs a new controlled comparison.'}
    (output / 'OFFLINE_TIMING.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({m: {k: v for k, v in row.items() if k != 'episodes'} for m, row in models.items()}, indent=2))


if __name__ == '__main__':
    main()
