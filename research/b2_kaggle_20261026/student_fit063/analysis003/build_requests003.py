"""Build the frozen 300-row plan for the B2 temporal-response experiment.

Question and competing predictions are fixed in
reports/b2_gripper_diagnosis_20261029/analysis001/NEXT_EXPERIMENT.md, written before this
file existed. Every row is derived from the byte-verified packet in the same shape the
existing 114-row plan uses, because the worker validates and consumes those fields:
sample_id, sample_sha256, known_goal_xy, past_accepted_action_range, history_end_exclusive,
chunk_target_frames, chunk_padding_count, immediate_teacher_action and action_chunk.

Selection is the only new thing: per episode five frames around the open->close flip, three
around the close->open flip, plus a seeded uniform sample. Flip frames are recomputed from the
frozen action array rather than read from a report, so the plan stands on the packet alone.
"""
import hashlib
import io
import json
import pathlib
import tarfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
PACKET = (ROOT / '.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare003'
          / 'host003/assets001/INPUT_PACKET.tar')
PACKET_SHA = '3bc209d957392d044589bffc0758be452a51bd1f07d9b2709112954c0bd0a36b'
PACKET_INDEX_SHA = '06667a286b387eff6edb0149ff72a04ef3424e4d57e869e9de4d2e9a19bd281d'
LABELS = ROOT / 'reports/b2_gripper_diagnosis_20261029/analysis001/LABEL_DISTRIBUTION.json'
OLD_PLAN = ROOT / 'reports/b2_kaggle_20261026/student_fit063/analysis002/REQUESTS.json'
SEED = 20261029
OUT_DIR = ROOT / 'reports/b2_kaggle_20261026/student_fit063/analysis003'
OUT = OUT_DIR / 'REQUESTS.json'


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def make_row(entry, array, frame, reasons, group):
    frame = int(frame)
    steps = list(range(frame, min(frame + 16, len(array))))
    sample = dict(sample_id='train:%s:%d' % (entry['id'], frame), cohort='base30_fit',
                  episode_id=entry['id'], root=entry['seed'], frame=frame,
                  reasons=list(reasons), source_members=entry['files'],
                  known_goal_xy=entry['initial_goal'][:2],
                  past_accepted_action_range=[0, frame], history_end_exclusive=True,
                  chunk_target_frames=steps, chunk_padding_count=16 - len(steps),
                  immediate_teacher_action=array[frame].tolist(),
                  action_chunk=array[steps].tolist(), group=group)
    sample['sample_sha256'] = sha(packed(sample))
    return sample


def main():
    labels = json.loads(LABELS.read_text(encoding='utf-8'))['frozen_training_array']
    fit_ids = [e['episode_id'] for e in labels['per_episode']]
    if len(fit_ids) != 30 or len(set(fit_ids)) != 30:
        raise SystemExit('expected 30 unique fit episodes in the label distribution')

    old = json.loads(OLD_PLAN.read_text(encoding='utf-8'))
    rows, arrays = [], {}
    with tarfile.open(PACKET) as archive:
        contract = json.load(archive.extractfile('deployment/cubeplace_contract.json'))
        episodes = {e['id']: e for e in contract['episodes']}
        for episode_id in fit_ids:
            entry = episodes[episode_id]
            if entry['partition'] != 'train' or episode_id not in contract['data']['base30_ids']:
                raise SystemExit('episode is not a fit member: ' + episode_id)
            spec = entry['files']['action']
            raw = archive.extractfile('deployment/' + spec['path']).read()
            if sha(raw) != spec['sha256']:
                raise SystemExit('action bytes differ from the contract: ' + episode_id)
            array = np.load(io.BytesIO(raw), allow_pickle=False)
            if array.shape != (entry['frames'], 4):
                raise SystemExit('action shape differs: ' + episode_id)
            arrays[episode_id] = (entry, array)

            sign = array[:, 3]
            open_close = np.flatnonzero((sign[:-1] < 0) & (sign[1:] > 0)) + 1
            close_open = np.flatnonzero((sign[:-1] > 0) & (sign[1:] < 0)) + 1
            if len(open_close) != 1 or len(close_open) != 1:
                raise SystemExit('expected exactly one flip each way in %s, got %d/%d'
                                 % (episode_id, len(open_close), len(close_open)))
            first, second = int(open_close[0]), int(close_open[0])
            for offset in (-2, -1, 0, 1, 2):
                if 0 <= first + offset < len(array):
                    rows.append(make_row(entry, array, first + offset,
                                         ['open_close_flip%+d' % offset], 'open_close_window'))
            for offset in (-1, 0, 1):
                if 0 <= second + offset < len(array):
                    rows.append(make_row(entry, array, second + offset,
                                         ['close_open_flip%+d' % offset], 'close_open_window'))

    used = {(r['episode_id'], r['frame']) for r in rows}
    frame_index = [(episode_id, frame) for episode_id in fit_ids
                   for frame in range(len(arrays[episode_id][1]))]
    if len(frame_index) != labels['denominator_frames']:
        raise SystemExit('frame index differs from the frozen denominator')
    available = [pair for pair in frame_index if pair not in used]
    picks = np.random.default_rng(SEED).choice(len(available), size=60, replace=False)
    picks.sort()
    for position in picks:
        episode_id, frame = available[int(position)]
        entry, array = arrays[episode_id]
        rows.append(make_row(entry, array, frame, ['uniform_20261029'], 'uniform_sample'))

    keys = [(r['episode_id'], r['frame']) for r in rows]
    if len(keys) != len(set(keys)) or len(rows) != 300:
        raise SystemExit('duplicate rows or wrong total: %d rows, %d unique'
                         % (len(rows), len(set(keys))))
    required = {'sample_id', 'sample_sha256', 'known_goal_xy', 'past_accepted_action_range',
                'history_end_exclusive', 'chunk_target_frames', 'chunk_padding_count',
                'immediate_teacher_action', 'action_chunk', 'root', 'source_members'}
    for record in rows:
        if not required <= set(record):
            raise SystemExit('row is missing a field the worker consumes: ' + record['sample_id'])

    plan = dict(old)
    plan['source_packet'] = str(PACKET.relative_to(ROOT))
    plan['source_packet_sha256'] = PACKET_SHA
    plan['packet_index_sha256'] = PACKET_INDEX_SHA
    plan['sample_rule'] = ('Per episode: the unique open->close sign change f with frames '
                           'f-2..f+2 (150 rows), the unique close->open sign change f2 with '
                           'frames f2-1..f2+1 (90 rows), then 60 frames drawn by '
                           'numpy.random.default_rng(20261029) from the frames not already '
                           'selected, in frozen fit order.')
    plan['budget'] = dict(authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
                          old_budget_changed=False, max_new_model_queries=300,
                          max_new_H16_chunks=300, optimizer_updates=0, native_calls=0,
                          teacher_queries=0, wall_seconds_cap=900, retries=0)
    plan['status'] = 'PREPARED_ONLY_NO_MODEL_EXECUTED'
    plan['counts'] = {'total': len(rows),
                      'open_close_window': sum(r['group'] == 'open_close_window' for r in rows),
                      'close_open_window': sum(r['group'] == 'close_open_window' for r in rows),
                      'uniform_sample': sum(r['group'] == 'uniform_sample' for r in rows),
                      'excluded_flip_frames': len(frame_index) - len(available)}
    plan['requests'] = rows
    plan.pop('plan_sha256', None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit('REQUESTS.json already exists; refusing to overwrite')
    OUT.write_text(json.dumps(plan, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'document_sha256': sha(packed(plan)),
                      'raw_file_sha256': sha(OUT.read_bytes()),
                      'counts': plan['counts'],
                      'written': str(OUT.relative_to(ROOT))}, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
