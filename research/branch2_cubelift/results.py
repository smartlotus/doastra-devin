"""Recompute all sixteen registered B2 units without loading a policy or environment."""
import argparse
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from .common import ROOT, LAB, RUN, REPORT, read, write, sha, digest


def analyse(out):
    c = read(RUN / 'CONTRACT.json')
    assert digest({k: v for k, v in c.items() if k != 'digest'}) == c['digest']
    if not out.resolve().is_relative_to(REPORT): raise ValueError('Report output outside B2 report')
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(LAB / 'src'))
    from manipulation_lab.specs import TaskSpec, Truth, SuccessTracker
    from manipulation_lab.runner import verify_episode
    rows, evidence, pairs = [], {}, {}
    for unit in c['units']:
        run = LAB / unit['run']
        row = {'root': unit['root'], 'model_seed': unit['model_seed'], 'run': unit['run'],
               'status': 'UNKNOWN', 'missing_reason': '', 'stable_lift_first_hit': 'UNKNOWN',
               'first_drop': 'UNKNOWN', 'original_task': 'cube_place', 'evaluated_endpoint': 'cube_lift',
               'split': 'DEVELOPMENT_DIAGNOSTIC', 'checkpoint_sha256': unit['checkpoint_sha256']}
        try:
            m = read(run / 'manifest.json')
            ident = m['identity']
            assert digest(ident) == m['identity_hash']
            assert sha(run / 'source.zip') == m['source_archive_sha256']
            with zipfile.ZipFile(run / 'source.zip') as z:
                for name, expected in ident['files'].items():
                    import hashlib
                    assert hashlib.sha256(z.read(name)).hexdigest() == expected
            assert ident['checkpoint_sha256'] == unit['checkpoint_sha256']
            assert ident['b2_endpoint']['contract_digest'] == c['digest']
            assert ident['spec']['task'] == 'cube_lift' and ident['source'] == 'student_act'
            assert m['seeds'] == [unit['root']] and m['jobs'][0]['seed'] == unit['root']
            assert ident['initial_recipes_sha256'] == digest([unit['recipe']])
            receipt = verify_episode(run / 'episodes/000', m)
            assert receipt['index'] == 0 and receipt['seed'] == unit['root']
            spec = TaskSpec(**ident['spec'])
            tracker = SuccessTracker(spec)
            events = dict.fromkeys(('bilateral_contact', 'off_table', 'height_reached', 'stable_lift'))
            witness = []
            max_streak = 0
            trace = run / 'episodes/000/trace.npz'
            with np.load(trace, allow_pickle=False) as blob:
                n = receipt['steps']
                for i in range(1, n + 1):
                    truth = Truth(**{k: blob[k][i] for k in Truth.__dataclass_fields__})
                    tracker.update(truth)
                    conditions = {'bilateral_contact': truth.fixed_contact and truth.moving_contact,
                                  'off_table': not truth.table_contact,
                                  'height_reached': truth.object_pose[2] >= spec.cube_half_size + spec.lift_height,
                                  'stable_lift': tracker.success}
                    max_streak = max(max_streak, tracker.stable_steps)
                    for key, condition in conditions.items():
                        if condition and events[key] is None:
                            events[key] = i
                            if key == 'stable_lift': witness = list(range(i - 4, i + 1))
                for name, index in events.items():
                    row['first_' + name + '_frame'] = index if index is not None else 'NOT_OBSERVED'
                    row['first_' + name + '_sim_time'] = float(blob['time'][index]) if index is not None else 'NOT_OBSERVED'
                assert tracker.success == receipt['success']
                initial = receipt['initial_state']
                assert initial['recipe_sha256'] == digest(unit['recipe'])
                assert digest(initial['state']) == initial['settled_state_sha256']
                key = str(unit['root'])
                if key in pairs: assert pairs[key] == initial['settled_state_sha256']
                pairs[key] = initial['settled_state_sha256']
                row.update(status='VALID', stable_lift_first_hit=bool(witness), steps=n,
                           stable_witness_frames=','.join(map(str, witness)), max_stable_streak=max_streak,
                           historical_lifted=bool(tracker.lifted), termination=receipt['termination'], error=receipt['error'],
                           trace_sha256=sha(trace), initial_state_sha256=initial['settled_state_sha256'],
                           policy_chunk_queries=receipt['inference']['chunk_queries'])
                # Independently compute first five-sample hit without SuccessTracker.
                grasp = blob['fixed_contact'].astype(bool) & blob['moving_contact'].astype(bool)
                elevated = blob['object_pose'][:, 2] >= spec.cube_half_size + spec.lift_height
                first_lift = grasp & elevated & ~blob['table_contact'].astype(bool)
                first_lift[0] = False
                ready = (np.maximum.accumulate(first_lift) & grasp & elevated &
                         (blob['linear_speed'] <= spec.max_linear_speed) & (blob['angular_speed'] <= spec.max_angular_speed))
                ready[0] = False
                windows = np.convolve(ready.astype(int), np.ones(5, dtype=int), mode='valid') if len(ready) >= 5 else np.array([])
                hits = np.flatnonzero(windows == 5) + 4
                assert bool(hits.size) == bool(witness)
                if hits.size: assert int(hits[0]) == events['stable_lift']
            evidence[unit['run']] = {'manifest_sha256': sha(run / 'manifest.json'), 'episode_receipt_sha256': sha(run / 'episodes/000/episode.json'),
                                      'trace_sha256': sha(trace), 'source_archive_sha256': m['source_archive_sha256'],
                                      'events': events, 'witness': witness, 'independent_vector_match': True}
        except (OSError, ValueError, KeyError, AssertionError, zipfile.BadZipFile) as exc:
            row['missing_reason'] = type(exc).__name__ + ': ' + str(exc)
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'STAGE_TABLE.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary = {}
    for seed in (886101, 886102):
        selected = [r for r in rows if r['model_seed'] == seed]
        valid = [r for r in selected if r['status'] == 'VALID']
        summary[str(seed)] = {'registered': len(selected), 'valid': len(valid), 'unknown': len(selected) - len(valid),
                             'bilateral_contact': sum(r['first_bilateral_contact_frame'] != 'NOT_OBSERVED' for r in valid),
                             'height_reached': sum(r['first_height_reached_frame'] != 'NOT_OBSERVED' for r in valid),
                             'stable_lift': sum(r['stable_lift_first_hit'] for r in valid),
                             'accepted_controls': sum(r['steps'] for r in valid),
                             'policy_chunk_queries': sum(r['policy_chunk_queries'] for r in valid),
                             'terminations': {k: sum(r['termination'] == k for r in valid) for k in sorted({r['termination'] for r in valid})}}
    result = {'status': 'COMPLETE_DIAGNOSTIC_EVIDENCE' if len(evidence) == 16 else 'INCOMPLETE_REGISTERED_DIAGNOSTIC',
              'contract_digest': c['digest'], 'registered': len(rows), 'valid': len(evidence), 'summary': summary,
              'pair_initial_state_sha256': pairs, 'native_qualification': read(RUN / 'NATIVE_QUALIFICATION.json'),
              'reserved_budget': read(RUN / 'BUDGET.json'), 'independent_vector_checks': len(evidence),
              'limits': ['Eight local-registry-excluded DEVELOPMENT roots; not independent confirmation or reliability estimate.',
                         'No numerical two-seed screening gate existed; no newly invented pass threshold.',
                         'Original known goal and command-memory pipeline; not RGB-only.',
                         'First-hit endpoint terminates early; full CubePlace performance/retention is NOT_MEASURED.',
                         'Original cached Truth/observation convention retained; copied-forward delta is descriptive only.',
                         'Drop UNKNOWN without a frozen accidental-drop definition; no training or teacher query.'],
              'next': 'Scientific decision by the same B2 web planner using all sixteen records, prior mixed-stage evidence and actual cumulative costs.'}
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules, 'Analysis must not load policy/simulator'
    write(out / 'RESULT_AUDIT.json', result)
    write(out / 'SOURCE_MANIFEST.json', {'files': evidence, 'contract_sha256': sha(RUN / 'CONTRACT.json'), 'analysis_sha256': sha(Path(__file__))})
    print(json.dumps({'status': result['status'], 'summary': summary}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True)
    analyse(p.parse_args().out)
