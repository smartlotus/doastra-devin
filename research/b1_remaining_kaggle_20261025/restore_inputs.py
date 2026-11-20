"""Restore original B1 training/validation bytes, without admitting a new run."""
import argparse
from pathlib import Path
from research.b1_exposure_screen_20261025.staging import DATA_SHA, CONTRACT_ID
from research.pusht_formal_act_20261024.portable_unit.manifest import (
    stage, verify, read, sha, digest, inside, atomic,
)


def audit(root):
    root = Path(root)
    outer = verify(root)
    c = read(root / outer['cubeplace_contract'])
    if c['contract_id'] != CONTRACT_ID or digest({k:v for k,v in c.items() if k != 'contract_id'}) != CONTRACT_ID:
        raise ValueError('Original scientific contract differs')
    train = set(c['data']['expanded_ids'])
    validation = set(c['data']['validation_ids'])
    reserved = {r['id'] for r in c['data']['reserved_test_metadata']}
    if len(train) != 120 or len(validation) != 9 or train & validation or (train | validation) & reserved:
        raise ValueError('Original split separation differs')
    rows = {r['id']:r for r in c['episodes']}
    if len(rows) != len(c['episodes']) or set(rows) != train | validation:
        raise ValueError('Unexpected episode membership')
    chain = read(root / outer['source_admission'])['units']
    provenance = {r['id']:r for r in chain}
    if len(provenance) != len(chain) or set(provenance) != set(rows):
        raise ValueError('Source admission differs')
    arrays = set()
    for key, row in rows.items():
        if row['partition'] != ('train' if key in train else 'validation'):
            raise ValueError('Episode partition differs')
        record = provenance[key]
        source = inside(root, 'provenance/manifest_' + row['source_manifest_sha256'] + '.json')
        receipt = inside(root, 'provenance/episode_' + key + '.json')
        if sha(source) != row['source_manifest_sha256'] or sha(receipt) != record['episode_receipt_sha256']:
            raise ValueError('Source receipt bytes differ')
        m, r = read(source), read(receipt)
        if (r['identity'],r['seed'],r['steps'],r['trace_sha256'],r['success'],r['error']) != (
            m['identity_hash'],row['seed'],row['frames'],row['trace_sha256'],True,None):
            raise ValueError('Source receipt semantics differ')
        if record['cached_features'] != row['files'] or record['raw_trace_sha256'] != row['trace_sha256']:
            raise ValueError('Cached feature provenance differs')
        for ref in row['files'].values():
            if sha(inside(root, ref['path'])) != ref['sha256'] or ref['path'] in arrays:
                raise ValueError('Array hash or membership differs')
            arrays.add(ref['path'])
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*.npy')}
    if actual != arrays or len(arrays) != 516:
        raise ValueError('Unexpected/missing arrays, including possible reserved test data')
    if sha(root/'ORIGINAL_DATASET_RECEIPT.json') != c['parent_bundle_sha256']:
        raise ValueError('Parent dataset differs')
    if digest(c['stats']) != c['data']['stats_sha256']:
        raise ValueError('Normalization statistics differ')
    return dict(status='ORIGINAL_INPUTS_RESTORED_NOT_LAUNCH_ADMISSION',
                archive_sha256=DATA_SHA, contract_id=CONTRACT_ID,
                assets_verified=len(outer['assets']), training_episodes=120,
                validation_episodes=9, training_arrays=480, validation_arrays=36,
                reserved_test_arrays=0, stats_sha256=c['data']['stats_sha256'],
                model_calls=0, optimizer_updates=0,
                remaining_runtime_requirements=['new remaining-model scope',
                    'cross-process qualification', 'midrun provider persistence'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    if Path(args.report).exists():
        raise FileExistsError('Preserve existing receipt')
    stage(args.archive, DATA_SHA, args.destination)
    result = audit(args.destination)
    atomic(args.report, result)
    print(result['status'])
