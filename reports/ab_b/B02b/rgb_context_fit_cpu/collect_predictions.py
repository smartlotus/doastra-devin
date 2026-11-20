"""Collect only bounded prediction tables from the exact completed CPU Save."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
TARGET = WORK / 'shard_01'
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_bytes())


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    sys.path.insert(0, str(ROOT / '.runtime/ops_ab_b/research/ab_b'))
    from drive_relay_worker import NoRedirect, source_response
    saved, prepared = read(TARGET / 'SAVE_RESPONSE.json'), read(TARGET / 'SHARD_PREPARED.json')
    ref = saved['ref'].removeprefix('/code/')
    expected = read(TARGET / 'notebook.ipynb')
    code = lambda book: [''.join(row['source']) for row in book['cells'] if row['cell_type'] == 'code']
    api = authenticated_api()
    def query(kind):
        request = kind()
        request.user_name, request.kernel_slug = ref.split('/')
        return request
    def identity():
        actual = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest))
        require((actual.metadata.ref, actual.metadata.id, actual.metadata.current_version_number, actual.metadata.is_private)
                == (ref, saved['kernelId'], 1, True) and code(json.loads(actual.blob.source)) == code(expected),
                'exact private saved source/version differs')
        return proof(actual.blob.source.encode())
    before = identity()
    status_request = query(ApiGetKernelSessionStatusRequest)
    status_request.version_label = 'v1'
    status = sdk_read(api, 'get_kernel_session_status', status_request).status.name
    require(status == 'COMPLETE', 'original saved session is not complete')
    request = query(ApiListKernelSessionOutputRequest)
    request.page_size = 100
    with api.build_kaggle_client() as client:
        listing = client.kernels.kernels_api_client.list_kernel_session_output(request)
    require(not listing.next_page_token, 'unexpected paged output inventory')
    entries = list(listing.files or [])
    compact_entries = [row for row in entries if row.file_name == 'AB_B_B02A_RESULT.json']
    require(len(compact_entries) == 1, 'compact result absent or ambiguous')
    def fetch(item, cap):
        with source_response(build_opener(NoRedirect()), item.url) as response:
            raw = response.read(cap+1)
        require(0 < len(raw) <= cap, 'bounded result table exceeds cap')
        return raw
    compact_raw = fetch(compact_entries[0], 256*1024)
    compact = json.loads(compact_raw)
    require(compact['status'] == 'COMPLETE' and compact['contract_id'] == prepared['contract_id']
            and compact['shard'] == 1 and compact['automatic_replay'] is False, 'compact compute is not complete')
    expected_names = {f'{arm}_{seed}_{point}_PREDICTIONS.npz' for arm in ('BASE', 'RGB_CONTEXT')
                      for seed in (954111001, 954111002) for point in ('INITIAL', 'FINAL')}
    members = {row['path']: row for row in compact['archive']['members']}
    require(expected_names <= members.keys(), 'original prediction-table inventory differs')
    output = WORK / 'prediction_readback'
    output.mkdir(exist_ok=True)
    collected, total = {}, len(compact_raw)
    for name in sorted(expected_names):
        items = [row for row in entries if Path(row.file_name).name == name]
        require(len(items) == 1 and members[name]['bytes'] <= 512*1024, 'table identity or size differs')
        destination = output / name
        if destination.exists():
            raw = destination.read_bytes()
        else:
            raw = fetch(items[0], 512*1024)
        pin = proof(raw)
        require(pin == {key: members[name][key] for key in ('bytes', 'sha256')}, 'original table bytes differ')
        total += len(raw)
        require(total <= 4*1024**2, 'total compact collection exceeds4MiB')
        if not destination.exists():
            with destination.open('xb') as stream:
                stream.write(raw)
        collected[name] = pin
    require(identity() == before, 'saved version changed during bounded collection')
    local_compact = output / 'AB_B_B02A_RESULT.json'
    if local_compact.exists():
        require(local_compact.read_bytes() == compact_raw, 'stored compact differs')
    else:
        with local_compact.open('xb') as stream:
            stream.write(compact_raw)
    receipt = dict(status='EXACT_SAVED_PREDICTION_TABLES_COLLECTED', observed_utc=datetime.now(timezone.utc).isoformat(),
                   compute=dict(ref=ref, kernel_id=saved['kernelId'], version=1, private=True, provider_status=status),
                   source=before, compact=proof(compact_raw), tables=collected, bytes_collected=total,
                   full_archive_downloaded=False, checkpoint_downloaded=False,
                   archive_acceptance='Separate private cloud publisher full-byte readback required.')
    destination = WORK / 'PREDICTION_COLLECTION_001.json'
    if destination.exists():
        previous = read(destination)
        require(previous['compact'] == receipt['compact'] and previous['tables'] == receipt['tables'], 'stored collection changed')
    else:
        with destination.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(receipt, stream, indent=2)
            stream.write('\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'tables'}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
