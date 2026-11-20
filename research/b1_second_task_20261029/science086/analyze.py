"""Finite reanalysis of existing B1 numerical evidence, without model imports.

Only writes reports/b1_second_task_20261029/science086/RESULT.json.
Run with a NumPy-capable Python and -B. No provider, pickle or Torch use.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b1_second_task_20261029/science086'
DATA = ROOT / '.runtime/b1_exposure_screen_20261025/staged_training001'
SCREEN = ROOT / 'reports/kaggle_adapter_20261024/b1_exposure_screen_output001/b1_exposure_screen001'
PRIOR = ROOT / 'reports/project_status_20261028'
INPUTS = {}


def checked(path, expected=None):
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        assert sha == expected, str(path)
    INPUTS[path.relative_to(ROOT).as_posix()] = dict(bytes=len(raw), sha256=sha)
    return raw


def read(path):
    return json.loads(checked(path))


def equal_episode(rows):
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row['episode_id']].append(np.abs(np.array(row['prediction']) - row['target']))
    return np.mean([np.mean(v, axis=0) for v in by_episode.values()], axis=0).tolist()


def main():
    contract = read(DATA / 'cubeplace_contract.json')
    actions = {}
    for e in contract['episodes']:
        if e['id'] not in contract['data']['expanded_ids']:
            continue
        p = DATA / e['files']['action']['path']
        checked(p, e['files']['action']['sha256'])
        a = np.load(p, allow_pickle=False)
        assert a.shape == (e['frames'], 4) and np.isfinite(a).all()
        actions[e['id']] = a
    schedule = read(ROOT / '.runtime/b1_exposure_screen_20261025/SCHEDULE.json')
    index = read(SCREEN / 'ARCHIVE.json')
    # Stream the large archive hash; never materialize checkpoints or extract it.
    h = hashlib.sha256()
    archive = SCREEN / 'RESULTS.tar'
    with archive.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    assert h.hexdigest() == index['sha256'] == '3ab8dc111b82c156150ed336e49f7e9622f2a0979c738c1a666d1e15217b4532'
    INPUTS[archive.relative_to(ROOT).as_posix()] = dict(bytes=archive.stat().st_size, sha256=h.hexdigest())
    all_rows = {}
    with tarfile.open(archive) as t:
        for arm in ('baseline', 'uniform', 'mixed'):
            rows = []
            for n, anchor in enumerate(schedule['anchors']):
                name = f'result/{arm}_{n:04}.json'
                raw = t.extractfile(name).read()
                assert hashlib.sha256(raw).hexdigest() == index['members'][name]
                row = json.loads(raw)
                assert {k: row[k] for k in anchor} == anchor
                assert np.array_equal(actions[row['episode_id']][row['frame']], row['target'])
                rows.append(row)
            all_rows[arm] = rows
    subsets = {}
    for name, predicate in {
        'lateral': lambda r: r['group'] == 'lateral',
        'retained_early': lambda r: r['group'] == 'retained' and r['frame'] < 16,
        'retained_early_zero_dx': lambda r: r['group'] == 'retained' and r['frame'] < 16 and r['target'][0] == 0,
        'retained_early_nonzero_dx': lambda r: r['group'] == 'retained' and r['frame'] < 16 and r['target'][0] != 0,
        'retained_later': lambda r: r['group'] == 'retained' and r['frame'] >= 16,
        'retained_immediately_after_lateral': lambda r: r['group'] == 'retained' and r['frame'] > 0 and abs(actions[r['episode_id']][r['frame']-1, 0]) > .2,
    }.items():
        subset = {}
        for arm, rows in all_rows.items():
            rr = [r for r in rows if predicate(r)]
            subset[arm] = dict(anchors=len(rr), episodes=len({r['episode_id'] for r in rr}),
                equal_episode_mae=equal_episode(rr),
                dx_abs_prediction_gt_point2=sum(abs(r['prediction'][0]) > .2 for r in rr),
                dx_mean_prediction=float(np.mean([r['prediction'][0] for r in rr])),
                dx_mean_target=float(np.mean([r['target'][0] for r in rr])))
        # One fixed anchor set per subset; paired episode differences avoid pooling long episodes.
        u = [r for r in all_rows['uniform'] if predicate(r)]
        m = [r for r in all_rows['mixed'] if predicate(r)]
        differences = defaultdict(list)
        for ur, mr in zip(u, m):
            differences[ur['episode_id']].append(abs(mr['prediction'][0]-mr['target'][0])-abs(ur['prediction'][0]-ur['target'][0]))
        dd = [float(np.mean(v)) for v in differences.values()]
        subset['paired_mixed_minus_uniform_dx'] = dict(mean=float(np.mean(dd)), improved_episodes=sum(v < 0 for v in dd), worsened_episodes=sum(v > 0 for v in dd), tied_episodes=sum(v == 0 for v in dd))
        subsets[name] = subset
    acceptance = read(ROOT / 'reports/kaggle_adapter_20261024/B1_EXPOSURE_SCREEN_ACCEPTANCE_001.json')
    for arm, rows in all_rows.items():
        for group in ('lateral', 'retained'):
            assert np.allclose(equal_episode([r for r in rows if r['group'] == group]), acceptance['metrics'][arm][group], atol=1e-12, rtol=0)
    prefix = read(PRIOR / 'b1_teacher_prefix_science014/RESULT_005.json')
    prefixes = []
    for model in prefix['models']:
        rr = [json.loads(checked(ROOT / ref['path'], ref['sha256'])) for ref in model['row_refs']]
        rr.sort(key=lambda r: r['frame'])
        a = np.array([r['teacher'] for r in rr]); p = np.array([r['raw_action'] for r in rr])
        on = a[:, 0] != 0; off = ~on
        assert on.sum() == 4 and off.sum() == 12
        prefixes.append(dict(model=model['model_id'], on_dx_mae=float(np.abs(p[on,0]-a[on,0]).mean()),
            off_dx_mae=float(np.abs(p[off,0]).mean()), on_dx_gt_point2=int((np.abs(p[on,0])>.2).sum()),
            off_dx_gt_point2=int((np.abs(p[off,0])>.2).sum()),
            teacher_first_zero_frame=int(np.where(off)[0][0]),
            prediction_dx_by_frame=p[:,0].tolist(), teacher_dx_by_frame=a[:,0].tolist()))
    # Extract actual position in the training objective, without claiming gradient attribution.
    read(PRIOR / 'b1_target_science015/RESULT.json')
    out = dict(status='EXISTING_NUMERIC_EVIDENCE_RECOMPUTED_NO_NEW_EXECUTION',
        raw_numeric_rows_verified=2724, training_action_arrays_verified=120,
        screen_subsets=subsets, teacher_prefixes=prefixes,
        limitations=['Training anchors only; no new behavior or independent confirmation.',
            'Early/lateral/zero labels are action-defined; not privileged semantic phases.',
            'Saved endpoint readout is lane0 with teacher history, not queued native deployment.',
            'No saved full predicted chunks: temporal shifts, lanes1..3, latent and native pipeline alternatives remain unidentified.',
            'Mixed changes observation exposure and objective composition together; causal objective test remains unexecuted.'],
        inputs=INPUTS)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'RESULT.json'
    if dest.exists():
        assert json.loads(dest.read_bytes()) == out
    else:
        dest.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=out['status'], rows=out['raw_numeric_rows_verified'], subsets=subsets, prefixes=prefixes), indent=2))


if __name__ == '__main__':
    main()
