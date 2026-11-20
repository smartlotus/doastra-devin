"""Read only original archives provided by Root; verify, then summarize geometry.

--archives is a JSON object mapping the four exact unit IDs to local archive paths.
No network/native/model imports. No archive extraction. Output is write-once.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile

from .analyze import ROOT, OUT, analyze, digest


def process(mapping):
    _, evidence = analyze()
    targets = {r['unit']: r for r in evidence['original_archive_recovery_candidates']
               if r['condition'] == 'target_x_p030'}
    if set(mapping) != set(targets):
        raise ValueError('Exact four shifted original units required')
    result = []
    initials = []
    for unit in sorted(targets):
        expected = targets[unit]
        path = Path(mapping[unit]).resolve()
        path.relative_to(ROOT)
        ref = expected['provider']
        if path.stat().st_size != ref['bytes']:
            raise ValueError('Original archive size differs')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != ref['sha256']:
                raise ValueError('Original archive SHA differs')
        with tarfile.open(path, 'r:*') as archive:
            members = archive.getmembers()
            allowed = {'OPEN.json', 'OPEN_PROVIDER.json', 'INITIAL.json', 'INITIAL_PIXELS.npz',
                       'TRAJECTORY.json', 'EVENTS.jsonl', 'PIXELS.npz', 'RESULT.json'}
            if len(members) != 8 or {m.name for m in members} != allowed or any(not m.isfile() for m in members):
                raise ValueError('Original inventory differs')
            payload = {}
            for member in members:
                if member.size > ref['bytes']:
                    raise ValueError('Member size exceeds original archive')
                raw = archive.extractfile(member).read()
                if member.name in expected['expected_members']:
                    if hashlib.sha256(raw).hexdigest() != expected['expected_members'][member.name]:
                        raise ValueError('Original COMMIT member SHA differs')
                if member.name.endswith('.json'):
                    payload[member.name] = json.loads(raw)
            trajectory = payload['TRAJECTORY.json']
            row = payload['RESULT.json']
            states, actions = trajectory['states'], trajectory['actions']
            if row['id'] != unit or len(actions) != 1000 or len(states) != 1001:
                raise ValueError('Original unit or trajectory length differs')
            if digest(payload['INITIAL.json']) != row['initial_sha256'] or states[0] != payload['INITIAL.json']:
                raise ValueError('Actual initial state differs')
            initials.append(row['initial_sha256'])
            dxy = [s['dxy'] for s in states]
            yaw = [s['yaw_error_deg'] for s in states]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in dxy+yaw):
                raise ValueError('Nonfinite geometry')
            success_steps = [i for i, (d, y) in enumerate(zip(dxy, yaw)) if d <= .015 and y <= 5]
            if success_steps or row['outcome'] != 'FAILURE':
                raise ValueError('Original failure predicate differs')
            result.append(dict(unit=unit, archive_sha256=ref['sha256'], steps=len(actions),
                state_keys=sorted(states[0]), trajectory_keys=sorted(trajectory),
                initial_dxy=dxy[0], min_dxy=min(dxy), min_dxy_step=dxy.index(min(dxy)), final_dxy=dxy[-1],
                initial_yaw_error_deg=yaw[0], min_yaw_error_deg=min(yaw),
                min_yaw_step=yaw.index(min(yaw)), final_yaw_error_deg=yaw[-1],
                translation_threshold_steps=sum(d <= .015 for d in dxy),
                yaw_threshold_steps=sum(y <= 5 for y in yaw),
                joint_success_steps=len(success_steps),
                first_translation_threshold_step=next((i for i,d in enumerate(dxy) if d <= .015), None),
                first_yaw_threshold_step=next((i for i,y in enumerate(yaw) if y <= 5), None),
                phases=[dict(step=i, dxy=dxy[i], yaw_error_deg=yaw[i]) for i in (0, 100, 250, 500, 750, 1000)],
                counters=trajectory['counters']))
    if len(set(initials)) != 1:
        raise ValueError('Actual paired initial snapshots differ')
    return dict(status='VERIFIED_ORIGINAL_FOUR_ARM_SINGLE_ROOT_GEOMETRY',
                actual_initial_state_pair_verified=True, rows=result,
                scope='Descriptive root2036103200 only; no new execution or confirmatory inference',
                contact_label_inferred=False, old004_exposure_cleared=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    args = parser.parse_args()
    result = process(json.loads(args.archives.read_bytes()))
    with (OUT / 'TRAJECTORY_ANALYSIS.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], units=len(result['rows']))))


if __name__ == '__main__':
    main()
