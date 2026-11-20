"""Bounded offline inventory, fixed sample requests and prediction scoring; never runs a model."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b2_kaggle_20261026/student_fit063'
PACKET = ROOT / '.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare003/host003/assets001/INPUT_PACKET.tar'
DIAG = ROOT / 'reports/b2_kaggle_20261026/student_native050/DIAGNOSTIC_002.json'
PREFIX = ROOT / 'reports/branch1_fresh_resume_20261022/OFFLINE_TEACHER_PREFIX_CONTRACT.json'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_bytes())

def member(tar, name, receipts, expected=None):
    matches = [m for m in tar.getmembers() if m.name == name]
    require(len(matches) == 1 and matches[0].isfile() and matches[0].size < 16*1024**2,
            'Duplicate, missing or oversized member: ' + name)
    raw = tar.extractfile(matches[0]).read()
    if expected is not None:
        require(sha(raw) == expected, 'Member SHA mismatch: ' + name)
    receipts[name] = sha(raw)
    return raw

def metrics(prediction, target):
    p, y = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    require(p.ndim == 2 and p.shape == y.shape and p.shape[1] == 4 and len(p) > 0
            and np.isfinite(p).all() and np.isfinite(y).all(), 'Invalid action rows')
    result = {'n': len(p), 'mae_per_dimension': np.abs(p-y).mean(0).tolist(),
              'mse_per_dimension': ((p-y)**2).mean(0).tolist()}
    for name, mask in [('closing', y[:, 3] > 0), ('opening', y[:, 3] < 0)]:
        result[name] = {'n': int(mask.sum()),
                        'gripper_mae': float(np.abs(p[mask, 3]-y[mask, 3]).mean()) if mask.any() else None,
                        'sign_agreement': float((np.sign(p[mask, 3]) == np.sign(y[mask, 3])).mean()) if mask.any() else None}
    return result

def selected_frames(action):
    """Purposive label-only selection, at most four frames per actual fit episode."""
    a = np.asarray(action)
    require(a.ndim == 2 and a.shape[1] == 4 and np.isfinite(a).all(), 'Invalid labels')
    close, opening = np.flatnonzero(a[:, 3] > 0), np.flatnonzero(a[:, 3] < 0)
    transition = np.flatnonzero((a[:-1, 3] < 0) & (a[1:, 3] > 0)) + 1
    choices = []
    if len(transition):
        choices += [(int(transition[0]-1), 'before_first_open_to_close'),
                    (int(transition[0]), 'first_open_to_close')]
    elif len(close):
        choices += [(int(close[0]), 'first_close_no_open_to_close_transition')]
    if len(close):
        choices += [(int(close[len(close)//2]), 'middle_close_by_index')]
    if len(opening):
        choices += [(int(opening[len(opening)//2]), 'middle_open_by_index')]
    grouped = {}
    for frame, reason in choices:
        grouped.setdefault(frame, []).append(reason)
    return sorted(grouped.items())

def verify_binding(binding, diagnostic, checkpoint):
    require(binding['model_sha256'] == diagnostic['model_sha256']
            and binding['data_contract_id'] == diagnostic['fresh_data_contract_id']
            and binding['item'] == dict(id=diagnostic['model_id'], dose=diagnostic['dose'], seed=diagnostic['optimizer_seed'])
            and checkpoint['sha256'] == diagnostic['checkpoint_sha256'] and checkpoint['step'] == 10000,
            'Student model/data/checkpoint binding differs')

def prepare():
    d = read(DIAG); b = d['binding']; prefix = read(PREFIX)
    receipts, packet_receipts = {}, {}
    local_inputs = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in
                    [DIAG, PREFIX, ROOT/'reports/b2_kaggle_20261026/student_mechanism054/RESULT.json',
                     ROOT/'reports/b2_kaggle_20261026/student_gripper056/RESULT.json']}
    for path, expected in b['observation_identity_refs'].items():
        require(sha((ROOT/path).read_bytes()) == expected, 'Preprocessing source drift')
        local_inputs[path] = expected
    with tarfile.open(ROOT/b['source_archive']['path']) as t:
        inventory = [{'name': m.name, 'bytes': m.size} for m in t if not m.name.startswith('native/prefix/')]
        raw = member(t, 'native/trace.npz', receipts, b['original_trace_sha256'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            trace = {k: z[k] for k in ('raw_action', 'action', 'queue_before', 'memory_channel')}
        saved = json.loads(member(t, 'offline_prefix/RESULT.json', receipts))
        binding = json.loads(member(t, 'STUDENT_BINDING.json', receipts))['model']
        require(saved['model_sha256'] == b['model_sha256'] and saved['model_id'] == b['model_id']
                and saved['contract_sha256'] == sha(PREFIX.read_bytes()), 'Saved prediction binding differs')
        rows = [json.loads(member(t, f'offline_prefix/FRAME_{i:02d}_RESULT.json', receipts,
                                 saved['row_sha256'][str(i)])) for i in range(16)]
        for i, row in enumerate(rows):
            require(row['frame'] == i and row['teacher'] == prefix['rows'][i]['teacher_action']
                    and row['memory_before'] == prefix['rows'][i]['memory_channel_before_action'],
                    'Saved prefix row alignment differs')
    requests = []
    with tarfile.open(PACKET) as t:
        index = json.loads(member(t, 'PACKET_INDEX.json', packet_receipts))['files']
        def get(name):
            return member(t, name, packet_receipts, index[name]['sha256'])
        contract = json.loads(get('deployment/cubeplace_contract.json'))
        checkpoint = json.loads(get('models/dose30_seed886101/SOURCE_CHECKPOINT.json'))
        verify_binding(binding, b, checkpoint)
        require(sha(packed({k:v for k,v in contract.items() if k != 'contract_id'})) == contract['contract_id']
                == b['fresh_data_contract_id'], 'Data contract differs')
        require(binding['base30_fit_ids'] == contract['data']['base30_ids'], 'Fit membership differs')
        stats = json.loads(get('models/dose30_seed886101/STATS.json'))
        require(sha(packed(stats)) == saved['stats_sha256'] == binding['shared_stats_sha256'], 'Saved prediction statistics differ')
        candidates = [m.name for m in t if any(s in m.name.lower() for s in ('predict', 'offline', 'inference_result'))]
        episodes = {r['id']:r for r in contract['episodes']}
        probe = [r for r in contract['episodes'] if r['seed'] == prefix['root']]
        require(len(probe) == 1 and probe[0]['id'] not in binding['base30_fit_ids'], 'Probe unexpectedly a fit member')
        for key, value in prefix['source_files'].items():
            require(probe[0]['files'][key] == value, 'Probe observation source differs')
        for episode_id in binding['base30_fit_ids']:
            row = episodes[episode_id]
            require(row['partition'] == 'train', 'Non-training sample')
            spec = row['files']['action']; raw = get('deployment/'+spec['path'])
            require(sha(raw) == spec['sha256'], 'Action contract differs')
            a = np.load(io.BytesIO(raw), allow_pickle=False)
            require(a.shape == (row['frames'], 4), 'Action frame count differs')
            for frame, reasons in selected_frames(a):
                steps = list(range(frame, min(frame+16, len(a))))
                sample = dict(sample_id=f'train:{episode_id}:{frame}', cohort='base30_fit',
                              episode_id=episode_id, root=row['seed'], frame=frame, reasons=reasons,
                              source_members=row['files'], known_goal_xy=row['initial_goal'][:2],
                              past_accepted_action_range=[0, frame], history_end_exclusive=True,
                              chunk_target_frames=steps, chunk_padding_count=16-len(steps),
                              immediate_teacher_action=a[frame].tolist(), action_chunk=a[steps].tolist())
                sample['sample_sha256'] = sha(packed(sample)); requests.append(sample)
    require(trace['action'].shape == trace['raw_action'].shape == (240, 4)
            and np.isfinite(trace['raw_action']).all(), 'Retained trace shape differs')
    require(np.array_equal(np.clip(trace['raw_action'], -1, 1), trace['action']), 'Raw/accepted action disagreement')
    query_frames = np.flatnonzero(trace['queue_before'] == 0)
    chosen = query_frames[np.linspace(0, len(query_frames)-1, 8, dtype=int)]
    for frame in chosen.tolist():
        sample = dict(sample_id=f'development:941001:{frame}', cohort='retained_development', frame=frame,
                      root=941001, trace_member='native/trace.npz', trace_sha256=b['original_trace_sha256'],
                      past_accepted_action_range=[0, frame], history_end_exclusive=True,
                      memory_channel=trace['memory_channel'][frame].tolist(),
                      saved_raw_action=trace['raw_action'][frame].tolist(), immediate_teacher_action=None,
                      known_goal_xy=b['observed_initial_state']['goal_pose'][:2],
                      chunk_target_frames=None, chunk_padding_count=None)
        sample['sample_sha256'] = sha(packed(sample)); requests.append(sample)
    identity = {k:b[k] for k in ('model_id', 'model_sha256', 'checkpoint_sha256', 'fresh_data_contract_id', 'observation_identity_sha256')}
    plan = dict(schema='student_fit063_requests_v1', identity=identity, preprocessing_sources=b['observation_identity_refs'],
                source_packet=str(PACKET.relative_to(ROOT)), trace_archive=b['source_archive']['path'],
                sample_rule='Each of 30 actual fit episodes: first open-to-close pair + middle close + middle open; deduplicate. Eight evenly indexed original queue-empty development frames.',
                inference_semantics='Immediate H16 chunk offset0 after policy reset at each sample; reconstruct strictly past accepted commands using frozen ControlMemory.commit. Normalize using frozen observation_batch. Teacher history on fit; original student history on development. No Truth input.',
                budget=dict(authorization='proposal_only_requires_root_resource_authorization', old_budget_changed=False,
                            max_new_model_queries=len(requests), max_new_H16_chunks=len(requests), optimizer_updates=0,
                            native_calls=0, teacher_queries=0, wall_seconds_cap=300, retries=0),
                status='PREPARED_ONLY_NO_MODEL_EXECUTED', requests=requests)
    probe_metrics = metrics([r['raw_action'] for r in rows], [r['teacher'] for r in rows])
    require(np.allclose(probe_metrics['mae_per_dimension'], saved['raw_action_mae'], atol=1e-15, rtol=0), 'Saved MAE differs')
    result = dict(status='REAL_SAVED_NONFIT_PROBE_REUSED_FIT_PREDICTIONS_MISSING', identity=identity,
                  local_input_sha256=local_inputs, student_member_sha256=receipts, packet_member_sha256=packet_receipts,
                  inspected_student_archive_inventory=inventory, packet_prediction_name_candidates=candidates,
                  nonfit_probe=dict(root=prefix['root'], episode_id=probe[0]['id'], dataset_partition=probe[0]['partition'],
                                    actual_model_fit_member=False, metrics=probe_metrics),
                  actual_fit_prediction_error=None, development_supervised_error=None,
                  development=dict(n=240, raw_gripper_min=float(trace['raw_action'][:,3].min()),
                                   raw_gripper_max=float(trace['raw_action'][:,3].max()),
                                   target_missing=True, legacy_status_preserved=d['legacy_result']),
                  new_model_queries=0, new_teacher_queries=0, new_native_calls=0,
                  plan_sha256=sha(packed(plan)), train_request_count=sum(r['cohort']=='base30_fit' for r in requests))
    return plan, result

def score(plan, prediction):
    require(prediction.get('plan_sha256') == sha(packed(plan)) and prediction.get('identity') == plan['identity'],
            'Wrong plan/model/checkpoint identity')
    require(prediction.get('semantics') == 'reset_immediate_raw_action_v1', 'Wrong prediction semantics')
    rows = prediction.get('rows', [])
    require(len(rows) == len(plan['requests']), 'Missing or excess prediction rows')
    by_id = {r['sample_id']:r for r in rows}
    require(len(by_id) == len(rows) and set(by_id) == {r['sample_id'] for r in plan['requests']}, 'Duplicate or wrong sample IDs')
    fit_p, fit_y, dev_p, dev_y = [], [], [], []
    for sample in plan['requests']:
        row = by_id[sample['sample_id']]
        require(row['sample_sha256'] == sample['sample_sha256'], 'Wrong sample content identity')
        p = np.asarray(row['raw_action'], dtype=float)
        require(p.shape == (4,) and np.isfinite(p).all(), 'Invalid prediction')
        if sample['cohort'] == 'base30_fit':
            fit_p.append(p); fit_y.append(sample['immediate_teacher_action'])
        else:
            dev_p.append(p); dev_y.append(sample['saved_raw_action'])
    return dict(status='IMPORTED_PREDICTIONS_NOT_INDEPENDENTLY_ATTESTED',
                fit_immediate_error=metrics(fit_p, fit_y), development_supervised_error=None,
                development_reproduction_discrepancy=metrics(dev_p, dev_y),
                note='Development reference is original student prediction, never a teacher label. Import validates identity/shape, not truth of claimed execution.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args(); target = args.output.resolve(); target.relative_to(OUT)
    require(not target.exists(), 'Output already exists; use a new directory')
    plan, result = prepare()
    if args.predictions:
        result['imported_score'] = score(plan, read(args.predictions))
        result['prediction_file_sha256'] = sha(args.predictions.read_bytes())
    target.mkdir(parents=True)
    for name, value in [('REQUESTS.json', plan), ('RESULT.json', result)]:
        with (target/name).open('x', encoding='utf8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
    print(json.dumps({'status':result['status'], 'fit_samples':result['train_request_count'],
                      'plan_sha256':result['plan_sha256'], 'new_model_queries':0}))

if __name__ == '__main__':
    main()
