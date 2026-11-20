"""Restore the manuscript's SmolVLA inputs from the accepted terminal version."""
import argparse
import hashlib
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'reports/three_lines_completion_20261104/act/finite_chain'))
from collect import load_receiver, preserve_interrupted
from common import OUTPUTS, lock, proof, put, read

ACCEPTANCE = ROOT / 'reports/three_lines_completion_20261031/smolvla/recovery054_native/ACCEPTANCE054.json'
PRIVATE = ROOT / '.runtime/three_lines_completion_20261031/smol_native054'
SUMMARY_FILES = {
    'runs/cloud/BUDGET.json', 'runs/cloud/PROMOTION_250.json', 'runs/cloud/VALIDATION_0.json',
    'runs/cloud/VALIDATION_250.json', 'runs/cloud/checkpoints/LATEST.json',
}


def bindings():
    record = read(ACCEPTANCE)
    home = Path(record['source_output_root']).resolve()
    assert home.parent == (OUTPUTS / 'smol054_native_latest001').resolve()
    files = {
        name: value for name, value in record['raw_files'].items()
        if name in SUMMARY_FILES or re.fullmatch(r'runs/cloud/evaluation/(0|250)/[0-9]+(_TRACE)?\.json', name)
    }
    assert SUMMARY_FILES.issubset(files)
    for step in (0, 250):
        assert sum(bool(re.fullmatch(fr'runs/cloud/evaluation/{step}/[0-9]+\.json', name)) for name in files) == 12
    return record['identity'], home, files


def snapshot():
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api

    identity, home, files = bindings()
    owner, slug = identity['ref'].split('/')
    api = authenticated_api()
    status = ApiGetKernelSessionStatusRequest()
    status.user_name, status.kernel_slug = owner, slug
    assert sdk_read(api, 'get_kernel_session_status', status).status.name == identity['provider_status'] == 'COMPLETE'
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug, request.version_label = owner, slug, 'v1'
    actual = sdk_read(api, 'get_kernel', request)
    meta = actual.metadata
    assert (meta.id, meta.current_version_number, meta.ref, meta.is_private) == (
        identity['kernel_id'], identity['version'], identity['ref'], True)
    assert hashlib.sha256(actual.blob.source.encode()).hexdigest() == identity['source_sha256']
    receiver = load_receiver()
    with api.build_kaggle_client() as client:
        entries, _ = receiver.pages(client.kernels.kernels_api_client, ApiListKernelSessionOutputRequest,
                                    'list_kernel_session_output', owner, slug, 'file_name')
    receiver.check_names(entry['name'] for entry in entries)
    wanted = {f'{home.name}/{name}' for name in files}
    selected = {entry['name']: entry['url'] for entry in entries if entry['name'] in wanted}
    assert selected.keys() == wanted
    path = PRIVATE / f'PAPER_RESTORE_{time.time_ns()}.private.json'
    put(path, dict(identity=identity, acceptance=proof(ACCEPTANCE), entries=selected))
    print(path, flush=True)


def restore(inventory_path):
    import requests

    identity, home, files = bindings()
    assert inventory_path.resolve().parent == PRIVATE.resolve()
    inventory = read(inventory_path)
    assert inventory['identity'] == identity and inventory['acceptance'] == proof(ACCEPTANCE)
    assert inventory['entries'].keys() == {f'{home.name}/{name}' for name in files}
    home.mkdir(parents=True, exist_ok=True)
    receiver = load_receiver()
    with lock(home.parent / '.paper_evidence_restore.lock'), requests.Session() as session:
        session.headers.update({'Accept-Encoding': 'identity', 'Connection': 'close'})
        deadline = time.monotonic() + 900
        for name, expected in files.items():
            target = home / name
            assert target.resolve().is_relative_to(home)
            if target.exists():
                assert proof(target) == expected, name
                continue
            pending = target.with_name(target.name + '.part')
            if pending.exists():
                preserve_interrupted(pending, home.parent, name, 'Interrupted paper evidence restoration')
            try:
                with session.get(inventory['entries'][f'{home.name}/{name}'], stream=True, timeout=(15, 90)) as response:
                    receiver.receive(response, target, expected=expected, deadline=deadline)
            except requests.RequestException as exc:
                raise RuntimeError(f'Original download interrupted for {name} ({type(exc).__name__})') from None
        receipt = home.parent / 'RESTORED_PAPER_EVIDENCE.json'
        if not receipt.exists():
            put(receipt, dict(status='ACCEPTED_SMOL054_PAPER_INPUTS_RESTORED', identity=identity,
                              acceptance=proof(ACCEPTANCE), files=files, full_output_restored=False,
                              provider_mutations=0, scientific_calls=0))
    print(f'Verified {len(files)} original SmolVLA manuscript inputs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path)
    args = parser.parse_args()
    if args.inventory:
        restore(args.inventory)
    else:
        snapshot()
