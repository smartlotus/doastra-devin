"""Publish tiny consumer artifacts only after actual independent complete readback."""
from pathlib import Path
import argparse
import json
import os
import shutil
import uuid

from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest
from research.pusht_dataset192_export_fix_20261023.sharded import validate, SCHEMA

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'reports/pusht_dataset192_cloud_20261022/run004'
TARGET = ROOT / 'deliverables/pusht_dataset192_20261022'


def require(value, message):
    if not value:
        raise ValueError(message)


def checked_artifacts(recovery):
    recovery = Path(recovery).resolve()
    require(any(recovery.is_relative_to(ROOT / 'reports' / name) for name in
                ('pusht_dataset192_export_fix_20261023', 'pusht_dataset192_mainline_recovery_v7_20261023')),
            'Unapproved recovery output scope')
    result = read(recovery / 'RESULT.json')
    require(result['status'] == 'DATA192_SAVED_DATA_RECOVERED_FULL_READBACK_NO_VM',
            'Actual independent complete recovery required')
    intent = read(recovery / 'INTENT.json')
    final = read(RUN / 'REMOTE_FINAL.json')
    terminal = read(RUN / 'CONTROLLER_FINAL.json')
    binding = ROOT / 'plans/pusht_dataset192_cloud_20261022/HOST_BINDING_GZIP32K_RUN004_20261023.json'
    require(intent['binding_sha256'] == sha(binding)
            and intent['source_final_sha256'] == sha(RUN / 'REMOTE_FINAL.json')
            and intent['source_release_sha256'] == sha(RUN / 'CONTROLLER_FINAL.json'),
            'Original cloud run and independent readback differ')
    require(result['release'] == terminal['release']
            and result['release']['status'] == 'RELEASE_CONFIRMED', 'Exact release required')
    require((recovery / 'INTENT.json').stat().st_mtime >= result['release']['absence_observed_epoch'],
            'Readback must follow original CPU release')
    artifact = final['artifact']
    require(result['artifact'] == artifact and artifact['transport_schema'] == SCHEMA,
            'Saved provider transport identity differs')
    validate(artifact)
    descriptor_path = recovery / 'DESCRIPTOR.json'
    require(descriptor_path.stat().st_size == artifact['descriptor']['bytes']
            and sha(descriptor_path) == artifact['descriptor']['sha256'], 'Real descriptor bytes differ')
    descriptor = read(descriptor_path)
    require(descriptor['artifact'] == artifact['artifact'] and descriptor['parts'] == artifact['parts'],
            'Actual descriptor contents differ from saved artifact')
    proof = result['full_readback']
    require(proof['status'] == 'SAVED_TAR_ALL_PARTS_FULL_SHA_AND_METADATA_RECOVERED'
            and proof['bytes'] == artifact['artifact']['bytes']
            and proof['sha256'] == artifact['artifact']['sha256']
            and proof['verified_parts'] == len(artifact['parts']), 'Whole artifact proof incomplete')
    metadata = recovery / 'SCIENTIFIC_METADATA'
    for part in artifact['parts']:
        receipt = read(metadata / ('PART_' + str(part['index']).zfill(4) + '.json'))
        require(receipt == {key: part[key] for key in ('index', 'bytes', 'sha256')},
                'Independent per-part receipt missing or changed')
    manifest_path, admission_path = metadata / 'manifest.json', metadata / 'ADMISSION_RECEIPT.json'
    manifest, admission = read(manifest_path), read(admission_path)
    require(admission == result['admission'] == final['compute_result']['receipt'],
            'Original scientific admission bytes/content differ')
    require(sha(manifest_path) == admission['manifest_sha256'] == proof['manifest_sha256']
            and sha(admission_path) == proof['admission_sha256'], 'Recovered metadata identity differs')
    require(manifest['contract_id'] == digest({k: v for k, v in manifest.items() if k != 'contract_id'})
            and manifest['schema'] == 'doastra.round2.portable.v1'
            and len(manifest['episodes']) == 96, 'Portable manifest identity differs')
    require(admission['status'] == 'PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS'
            and [admission[k] for k in ('registered', 'new_attempted', 'new_raw_audited', 'old_raw_audited', 'selected', 'base')]
            == [192, 32, 32, 112, 96, 24], 'Scientific denominator or selection differs')
    require(manifest['data']['normalization_sha256'] == digest(manifest['stats']) == admission['normalization_sha256'],
            'Base24 statistics identity differs')
    selection = next(a for a in manifest['assets'] if a['relative_path'] == admission['selection_asset'])
    require(selection['sha256'] == admission['selection_sha256'], 'Selection asset differs')
    provider = dict(artifact, manifest_sha256=sha(manifest_path), manifest_contract_id=manifest['contract_id'],
        normalization_sha256=admission['normalization_sha256'], selection_sha256=admission['selection_sha256'],
        pool_contract_id=admission['pool_contract_id'], collection_contract_id=admission['collection_contract_id'],
        post_release_readback_receipt=dict(path=(recovery / 'RESULT.json').relative_to(ROOT).as_posix(),
            sha256=sha(recovery / 'RESULT.json'), status=result['status']),
        scientific_receipt_preserved=True, formal_training_started=False)
    return manifest_path, admission_path, provider


def publish(recovery):
    manifest, admission, provider = checked_artifacts(recovery)
    if TARGET.exists():
        require((TARGET / 'manifest.json').read_bytes() == manifest.read_bytes()
                and (TARGET / 'ADMISSION_RECEIPT.json').read_bytes() == admission.read_bytes()
                and read(TARGET / 'DATASET_PROVIDER_REF.json') == provider, 'Existing delivery differs; no overwrite')
        return dict(status='IDENTICAL_VERIFIED_DELIVERY_ALREADY_PRESENT', path=str(TARGET))
    stage = TARGET.parent / ('.data192_pending_' + uuid.uuid4().hex)
    stage.resolve().relative_to(ROOT); TARGET.resolve().relative_to(ROOT)
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, stage / 'manifest.json')
    shutil.copyfile(admission, stage / 'ADMISSION_RECEIPT.json')
    with (stage / 'DATASET_PROVIDER_REF.json').open('x', encoding='utf8') as stream:
        json.dump(provider, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.rename(stage, TARGET)  # Fresh same-filesystem directory only; existing artifacts are never replaced.
    return dict(status='VERIFIED_DATASET_THREE_FILES_PUBLISHED', path=str(TARGET),
                sha256={p.name: sha(p) for p in TARGET.iterdir() if p.is_file()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--recovery', required=True)
    args = parser.parse_args(); print(json.dumps(publish(args.recovery)))
