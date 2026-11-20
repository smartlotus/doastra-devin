"""Close out the original cache with a bounded RAM-only archive read."""
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT/'.runtime/ab_b_local_20261110/coverage_cache_cpu_001'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def array_proof(array):
    return dict(bytes=array.nbytes, sha256=sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                shape=list(array.shape), dtype=str(array.dtype))


def read(path):
    return json.loads(path.read_bytes())


def verify(raw, spec, result, accepted):
    require(result['contract_id'] == accepted['contract_id'] == spec['contract_id']
            and result['status'] == 'COMPLETE' and result['failure'] is result['pending'] is None,
            'cache compute is incomplete')
    require(proof(raw) == {key: accepted['uploaded'][key] for key in ('bytes', 'sha256')}
            == {key: result['archive'][key] for key in ('bytes', 'sha256')}, 'full cache archive differs')
    require(accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and accepted['compute']['kernel_id'] == 145206144 and accepted['compute']['version'] == 1
            and accepted['compute']['ref'] == spec['cloud_ref'], 'cache acceptance identity differs')
    require(result['counts'] == result['returned_counts'] == result['attempted_counts'] == spec['limits']
            and result['active_seconds'] <= 1800, 'cache work budget differs')
    expected = {row['path']: row for row in result['archive']['members']}
    names = {'CACHE_RECEIPT.json', 'CONDITION_CACHE.npz', 'ENCODER_LEDGER.json',
             'NATIVE_RUNTIME.json', 'RECOVERY_RESULT.json', 'TERMINAL.json'}
    require(set(expected) == names, 'cache archive inventory differs')
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for row in archive:
            require(row.isfile() and row.name in names and row.name not in members
                    and row.size == expected[row.name]['bytes'], 'unsafe cache archive member')
            with archive.extractfile(row) as stream:
                body = stream.read(row.size+1)
            require(proof(body) == {key: expected[row.name][key] for key in ('bytes', 'sha256')},
                    'cache member hash differs')
            members[row.name] = body
    require(set(members) == names, 'cache archive member missing')
    values = {name: json.loads(body) for name, body in members.items() if name.endswith('.json')}
    cache = values['CACHE_RECEIPT.json']
    ledger, runtime = values['ENCODER_LEDGER.json'], values['NATIVE_RUNTIME.json']
    require(values['TERMINAL.json'] == {key: value for key, value in result.items() if key != 'archive'}
            and values['RECOVERY_RESULT.json'] == result['worker']
            and result['worker']['cache'] == cache and ledger == result['ledger']
            and runtime == result['native_runtime'], 'archive records differ from accepted compact')
    require(ledger['complete'] is True and ledger['pending'] is None
            and ledger['attempted'] == ledger['returned'] == ledger['validated'] == 1524
            and ledger['unique_histories'] == 1522 and ledger['determinism_repeats'] == 2
            and runtime['encoder_tensor_sha256'] == spec['encoder_tensor_sha256']
            and runtime['encoder_tensor_unchanged'] is True
            and runtime['student_head_forwards'] == runtime['diffusion_policy_queries']
                == runtime['native_controls'] == runtime['optimizer_updates'] == 0,
            'encoder identity or call accounting differs')
    payload = members['CONDITION_CACHE.npz']
    require(cache['output'] == dict(path='CONDITION_CACHE.npz', **proof(payload)),
            'cache payload receipt differs')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        require(len(archive.infolist()) == 9
                and sum(row.file_size for row in archive.infolist()) <= 4*1024**2
                and all(Path(row.filename).name == row.filename and row.filename.endswith('.npy')
                        for row in archive.infolist()), 'cache expansion or paths differ')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    require(set(arrays) == {'conditions', 'labels', 'train', 'source_kind', 'ancestors',
                           'anchors', 'history_sha256', 'minimum', 'span'}, 'cache fields differ')
    require({name: array_proof(value) for name, value in arrays.items()} == cache['arrays'],
            'cache array proof differs')
    require(arrays['conditions'].shape == (1522, 266) and arrays['conditions'].dtype == np.float32
            and np.isfinite(arrays['conditions']).all() and arrays['labels'].shape == (1522, 6, 2)
            and arrays['labels'].dtype == np.float32 and np.isfinite(arrays['labels']).all()
            and arrays['train'].dtype == np.bool_ and int(arrays['train'].sum()) == 1299
            and len(cache['roots']) == 32 and cache['total_windows'] == cache['encoder_calls'] == 1522,
            'cache shape, values or split differs')
    minimum = np.asarray(spec['action_stats']['action']['min'], np.float32)
    span = np.asarray(spec['action_stats']['action']['max'], np.float32)-minimum
    require(np.array_equal(arrays['minimum'], minimum) and np.array_equal(arrays['span'], span),
            'original action normalization differs')
    cursor = 0
    for row in spec['historical_manifest']['episodes']:
        count = row['h6_windows']
        part = slice(cursor, cursor+count)
        require(np.all(arrays['source_kind'][part] == 'historical')
                and np.all(arrays['ancestors'][part] == row['ancestor'])
                and np.all(arrays['train'][part] == (row['partition'] == 'train'))
                and np.array_equal(arrays['anchors'][part], np.arange(count, dtype=np.int64)*6)
                and array_proof(arrays['labels'][part])['sha256'] == row['executed_h6_label_sha256'],
                'historical labels, clock, ancestry or split differs')
        cursor += count
    require(cursor == 1168, 'historical denominator differs')
    for root, audit in zip(spec['recovery_roots'], spec['recovery_audit'], strict=True):
        count = audit['full_windows']
        part = slice(cursor, cursor+count)
        require(np.all(arrays['source_kind'][part] == 'recovery')
                and np.all(arrays['ancestors'][part] == root['physical_root_sha256'])
                and arrays['train'][part].all()
                and np.array_equal(arrays['anchors'][part], root['cut_after_executed_control']+6*np.arange(count))
                and array_proof(arrays['labels'][part]) == audit['arrays']['actions']
                and array_proof(arrays['history_sha256'][part]) == audit['arrays']['input_sha256'],
                'recovery labels, approved history or ancestry differs')
        cursor += count
    require(cursor == 1522 and all(len(value) == 64 and set(value) <= set('0123456789abcdef')
            for value in arrays['history_sha256']), 'cache history digest format differs')
    return dict(status='CACHE_BYTES_LABELS_SPLIT_AND_ENCODER_RECEIPTS_VERIFIED',
        observed_utc=datetime.now(timezone.utc).isoformat(), contract_id=spec['contract_id'],
        compute=accepted['compute'], archive=accepted['uploaded'], cache_npz=cache['output'],
        total_windows=1522, historical_train=945, historical_diagnostic=223, recovery_train=354,
        arrays=cache['arrays'], encoder_calls=1524, active_seconds=result['active_seconds'],
        encoder_ledger=ledger, runtime=runtime, raw_archive_or_arrays_persisted=False,
        teacher_queries=0, policy_queries=0, physics_controls=0, optimizer_updates=0,
        validation_scope='Actual cache bytes, labels, source clocks, source groups, recovery input hashes, normalization and encoder receipts. No independent repeated encoder inference.',
        host_archive_read_bytes=len(raw))


if __name__ == '__main__':
    spec = read(WORK/'CONTRACT_FROZEN.json')
    folder = WORK/'shard_01'
    accepted = read(folder/'ARCHIVE_ACCEPTANCE.json')
    compact = folder/'drive_relay/AB_B_B02A_RESULT.json'
    require(accepted['compact_result'] == proof(compact.read_bytes()), 'accepted compact changed')
    require(sha256(json.dumps({key: value for key, value in spec.items() if key != 'contract_id'},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest() == spec['contract_id'], 'frozen cache contract changed')
    sys.path.insert(0, str(ROOT))
    sys.path.append(str(ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    from research.kaggle_adapter_20261024.account import authenticated_api
    request = ApiDownloadKernelOutputRequest()
    request.owner_slug, request.kernel_slug = spec['cloud_ref'].split('/')
    request.file_path, request.version_number = 'AB_B_B02A_NATIVE.tar', 1
    require(accepted['uploaded']['bytes'] <= 16*1024**2, 'RAM-only cache archive bound exceeded')
    with authenticated_api().build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.download_kernel_output(request)
        raw = response.content
        response.close()
    result = verify(raw, spec, read(compact), accepted)
    with (HERE/'CACHE_VALIDATION_001.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in
        ('status', 'total_windows', 'historical_train', 'historical_diagnostic', 'recovery_train',
         'encoder_calls', 'active_seconds', 'host_archive_read_bytes')}, indent=2))
