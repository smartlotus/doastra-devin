"""Read-only placement diagnosis on committed development/train/validation traces."""
import numpy as np
from .storage import ROOT, PROJECT, inside, read_json, file_hash, digest
from .specs import TaskSpec, SuccessTracker, Truth


def release_events(trace, spec):
    actions = trace['action']
    target = np.vstack([np.zeros(3), np.cumsum(actions[:, :3], axis=0)]) * spec.max_delta + [.22, -.04, .09]
    tracker = SuccessTracker(spec)
    events, prior = [], -1.
    for t, a in enumerate(actions):
        if t:
            tracker.update(Truth(**{k: trace[k][t] for k in Truth.__dataclass_fields__}))
        if tracker.lifted and prior > 0 and a[3] <= 0:
            goal, ee, obj = trace['goal_pose'][t, :3], trace['ee_pose'][t, :3], trace['object_pose'][t, :3]
            events.append({'step': t, 'object_goal_mm': float(np.linalg.norm(obj[:2] - goal[:2]) * 1000),
                'ee_goal_mm': float(np.linalg.norm(ee[:2] - goal[:2]) * 1000),
                'target_goal_mm': float(np.linalg.norm(target[t, :2] - goal[:2]) * 1000),
                'target_ee_gap_mm': float(np.linalg.norm(target[t] - ee) * 1000),
                'object_ee_xy_offset_mm': ((obj[:2] - ee[:2]) * 1000).tolist(),
                'target_z_mm': float(target[t, 2] * 1000), 'object_z_mm': float(obj[2] * 1000)})
        prior = float(a[3])
    return events


def audit():
    from .horizon_runtime import load_plan
    p = load_plan()
    groups = {}
    for u in p['units']:
        if u['kind'] == 'evaluation' and u['execution_steps'] != 4:
            continue
        run = inside(u['run'])
        m = read_json(run / 'manifest.json')
        rows = []
        for i, seed in enumerate(m['seeds']):
            folder = run / 'episodes' / f'{i:03d}'
            receipt = read_json(folder / 'episode.json')
            trace = folder / 'trace.npz'
            if file_hash(trace) != receipt['trace_sha256']:
                raise ValueError('Placement source trace changed')
            with np.load(trace, allow_pickle=False) as b:
                events = release_events(b, TaskSpec(**m['identity']['spec']))
            rows.append({'seed': seed, 'success': receipt['success'], 'events': events,
                         'trace': str(trace), 'trace_sha256': receipt['trace_sha256']})
        groups[u['id']] = rows
    ds = ROOT / 'datasets/c_base_v2_pool_20261001'
    envelope = read_json(ds / 'bundle.json')
    b = envelope['payload']
    if digest(b) != envelope['sha256']:
        raise ValueError('Training bundle checksum changed')
    lookup = {r['id']: r for r in b['episodes']}
    for partition in ('train', 'validation'):
        rows = []
        for key in b['splits'][partition]:
            r = lookup[key]
            source = inside(r['source_run'])
            m = read_json(source / 'manifest.json')
            if file_hash(source / 'manifest.json') != r['source_manifest_sha256']:
                raise ValueError('Training/validation provenance changed')
            trace = source / 'episodes' / f"{r['source_index']:03d}" / 'trace.npz'
            if file_hash(trace) != r['trace_sha256']:
                raise ValueError('Training/validation trace changed')
            with np.load(trace, allow_pickle=False) as blob:
                events = release_events(blob, TaskSpec(**m['identity']['spec']))
                actions = blob['action']
                sampled = np.load(ds / r['files']['action']['path'], allow_pickle=False)
                np.testing.assert_allclose(sampled, actions, rtol=0, atol=1e-7)
            rows.append({'seed': r['seed'], 'success': True, 'events': events, 'trace': str(trace), 'trace_sha256': r['trace_sha256']})
        groups[partition] = rows
    summaries = {}
    for name, rows in groups.items():
        for outcome in (True, False):
            selected = [r for r in rows if r['success'] == outcome]
            events = [r['events'][0] for r in selected if r['events']]
            summaries[f'{name}_{outcome}'] = {'episodes': len(selected), 'first_release_events': len(events),
                'medians': {key: float(np.median([e[key] for e in events])) if events else None
                    for key in ('object_goal_mm', 'ee_goal_mm', 'target_goal_mm', 'target_ee_gap_mm')},
                'bad_release_control_target_outside_18mm': sum(e['target_goal_mm'] > 18 for e in events),
                'bad_release_ee_outside_18mm': sum(e['ee_goal_mm'] > 18 for e in events)}
    return {'schema': 'placement-offline-audit-v1', 'groups': groups, 'summaries': summaries,
        'no_new_episodes': True, 'test_partition_arrays_opened': False, 'bundle_sha256': file_hash(ds / 'bundle.json'),
        'scope': 'Observational first release-command-after-lift events; not causal proof or a new policy result'}


if __name__ == '__main__':
    import json
    out = PROJECT / 'reports/cubeplace_placement_20261010'
    out.mkdir(parents=True, exist_ok=True)
    result = audit()
    (out / 'OFFLINE_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['summaries'], indent=2))
