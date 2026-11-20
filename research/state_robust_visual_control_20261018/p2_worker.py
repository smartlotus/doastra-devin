"""Fail-closed P2 worker scaffold for the two-source FULL/MASK contract.

Preparation validates identities and storage without constructing a policy. The
run entry refuses while the candidate contract has execution_enabled=false.
Actual training/evaluation will be added only after the source-aware route and
checkpoint semantics are reviewed at its real scope.
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/state_robust_visual_control_20261018'
CONTRACT = OUT / 'P2_CONTRACT_CANDIDATE_REVISED.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_contract():
    contract = json.loads(CONTRACT.read_text(encoding='utf-8'))
    raw = json.dumps({k: v for k, v in contract.items() if k != 'contract_digest'},
                     ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(raw).hexdigest() != contract['contract_digest']:
        raise ValueError('P2 contract digest drift')
    if contract['status'] != 'FROZEN_CANDIDATE_NOT_LAUNCHED':
        raise ValueError('Unexpected P2 contract status')
    return contract


def verify_source_bundles(contract):
    rows = {}
    for source_id, item in contract['source_bundles'].items():
        path = ROOT / item['path']
        if sha(path) != item['sha256']:
            raise ValueError('Source bundle drift: ' + source_id)
        bundle = json.loads(path.read_text(encoding='utf-8'))
        if bundle['source_id'] != source_id:
            raise ValueError('Source bundle ID mismatch: ' + source_id)
        if bundle['chunk_size'] != 16 or bundle['execution_horizon'] != 6:
            raise ValueError('Chunk/execution protocol drift: ' + source_id)
        if bundle['action_semantics'] != 'absolute planar mocap XY meters':
            raise ValueError('Action semantics drift: ' + source_id)
        rows[source_id] = dict(path=str(path.relative_to(ROOT)), sha256=item['sha256'],
                               rows=len(bundle['rows']), stats=bundle['stats'])
    return rows


def prepare():
    contract = load_contract()
    bundles = verify_source_bundles(contract)
    disk = shutil.disk_usage(ROOT)
    cap = contract['budget']['persistent_output_cap_bytes']
    floor = contract['budget']['free_floor_bytes']
    temp = contract['budget']['temporary_checkpoint_reservation_bytes']
    if disk.free < floor + temp:
        raise RuntimeError('P2 free-floor admission failed')
    result = dict(status='PREPARED_SOURCE_AWARE_P2_NOT_LAUNCHED', contract_digest=contract['contract_digest'],
                  execution_enabled=contract['execution_enabled'], launch_authorized=contract['launch_authorized'],
                  source_bundles=bundles, roots=contract['evaluation']['roots'],
                  conditions=contract['evaluation']['conditions'], models=contract['models'],
                  evaluation_units=contract['evaluation']['total_units'],
                  disk_free_bytes=disk.free, persistent_cap_bytes=cap,
                  free_floor_bytes=floor, temporary_checkpoint_reservation_bytes=temp,
                  model_constructed=False, cuda_calls=0, physics_steps=0,
                  optimizer_updates=0, policy_queries=0)
    path = OUT / 'P2_PREPARATION.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        # Disk free bytes are an observation, not part of the immutable
        # preparation identity. All contract/source/counter fields must match.
        stable_old = {k: v for k, v in old.items() if k != 'disk_free_bytes'}
        stable_new = {k: v for k, v in result.items() if k != 'disk_free_bytes'}
        if stable_old != stable_new:
            raise ValueError('Existing P2 preparation differs; do not overwrite')
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def run():
    contract = load_contract()
    if not contract['execution_enabled'] or not contract['launch_authorized']:
        raise RuntimeError('P2 execution is disabled until an admitted contract explicitly enables launch')
    raise NotImplementedError('Source-aware training/evaluation worker is not yet admitted')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    args = parser.parse_args()
    print(json.dumps(prepare() if args.action == 'prepare' else run(), ensure_ascii=False, indent=2))
