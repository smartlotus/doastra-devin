"""CPU-only paired schedules and train-only diagnostic anchors, without launching."""
import hashlib
import io
import json
import tarfile
from pathlib import Path
import numpy as np

DATA_SHA = 'ad2eac2dcb2e8717163805e0f4aaaff204475663f774833e68a37ddd0125ba21'
CONTRACT_ID = '8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795'
SEED = 1945001
UPDATES = 1000
BATCH = 4
HORIZON = 16


def load_training(archive_path):
    with Path(archive_path).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != DATA_SHA:
            raise ValueError('Frozen training archive differs')
    with tarfile.open(archive_path, 'r|*') as t:
        for m in t:
            if m.name == 'cubeplace_contract.json':
                contract = json.load(t.extractfile(m)); break
        else: raise ValueError('Missing data contract')
    if contract['contract_id'] != CONTRACT_ID:
        raise ValueError('Data contract differs')
    ids = contract['data']['expanded_ids']
    if len(ids) != 120 or len(set(ids)) != 120:
        raise ValueError('Expected 120 unique training episodes')
    rows = {r['id']: r for r in contract['episodes'] if r['id'] in ids}
    paths = {r['files']['action']['path']: k for k,r in rows.items()}
    actions = {}
    with tarfile.open(archive_path, 'r|*') as t:
        for m in t:
            if m.name not in paths: continue
            k = paths[m.name]; raw = t.extractfile(m).read()
            if hashlib.sha256(raw).hexdigest() != rows[k]['files']['action']['sha256']:
                raise ValueError('Action member hash differs')
            a = np.load(io.BytesIO(raw), allow_pickle=False)
            if a.shape != (rows[k]['frames'], 4) or not np.isfinite(a).all():
                raise ValueError('Malformed training actions')
            actions[k] = a
    if set(actions) != set(ids): raise ValueError('Missing training actions')
    return ids, actions


def build(ids, actions, *, updates=UPDATES, seed=SEED):
    if not ids or len(ids) != len(set(ids)) or set(ids) != set(actions):
        raise ValueError('Unique matched episode inventory required')
    if type(updates) is not int or updates <= 0:
        raise ValueError('Positive finite update count required')
    candidates, anchors = {}, []
    for k in ids:
        a = actions[k]
        if a.ndim != 2 or a.shape[1] != 4 or not len(a) or not np.isfinite(a).all():
            raise ValueError('Malformed action array')
        # Candidates begin at a lateral target, so it is actually supervised.
        starts = np.flatnonzero(abs(a[:, 0]) > .2).tolist()
        retained = np.flatnonzero(abs(a[:, 0]) <= .2).tolist()
        if not starts or not retained:
            raise ValueError('Both lateral and retained anchors required; no fallback')
        candidates[k] = starts
        for group, values in [('lateral', starts), ('retained', retained)]:
            # Up to four deterministic targets per group; no validation/test input.
            chosen = sorted(set(values[int(i)] for i in np.linspace(0, len(values)-1, min(4,len(values)))))
            anchors.extend({'episode_id':k,'frame':v,'group':group} for v in chosen)
    ep_rng, start_rng, mix_rng, motion_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    uniform, mixed = [], []
    for _ in range(updates*BATCH):
        k = ids[int(ep_rng.integers(len(ids)))]; n = len(actions[k])
        start = int(start_rng.integers(n))
        choose_motion = bool(mix_rng.random() < .5)
        candidate = int(motion_rng.choice(candidates[k])) if choose_motion else start
        uniform.append({'episode_id':k,'start_frame':start})
        mixed.append({'episode_id':k,'start_frame':candidate,'branch':'lateral' if choose_motion else 'uniform'})
    return {'seed':seed,'updates_per_arm':updates,'batch_size':BATCH,'horizon':HORIZON,
            'uniform':uniform,'mixed':mixed,'anchors':anchors,
            'scope':'Training-fit mechanism screen, not independent validation or original six-model continuation'}


def exposure(schedule, actions):
    result = {}
    for arm in ('uniform','mixed'):
        valid = lateral = 0
        for row in schedule[arm]:
            a = actions[row['episode_id']][row['start_frame']:row['start_frame']+HORIZON]
            valid += len(a); lateral += int((abs(a[:,0]) > .2).sum())
        result[arm] = {'windows':len(schedule[arm]),'valid_slots':valid,
                       'lateral_slots':lateral,'lateral_share':lateral/valid}
    return result
