"""Accept fresh-CPU readback explicitly; never relabel it as a zero-VM audit."""
from pathlib import Path
import argparse
import json
import os
import shutil
import uuid

from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest
from research.pusht_dataset192_export_fix_20261023.sharded import validate, SCHEMA
from .publish_delivery import require, ROOT, TARGET


def check(run):
    run = Path(run).resolve()
    run.relative_to(ROOT/'reports/pusht_dataset192_cloud_readback_20261023')
    accepted = read(run/'FINAL_ACCEPTANCE.json')
    terminal = read(run/'CONTROLLER_FINAL.json')
    owned = read(run/'BINDING.json')
    intent = read(run/'INTENT.json')
    returned = run/'RETURNED'
    final, ended = read(returned/'FINAL.json'), read(returned/'JOB_EXIT.json')
    source_run = ROOT/'reports/pusht_dataset192_cloud_20261022/run004'
    source, source_terminal = read(source_run/'REMOTE_FINAL.json'), read(source_run/'CONTROLLER_FINAL.json')
    require(accepted['status'] == 'DATA192_FRESH_CPU_INDEPENDENT_READBACK_VERIFIED_RELEASED'
            and terminal['error'] is None and terminal['release']['status'] == 'RELEASE_CONFIRMED',
            'Independent verifier has not completed and released successfully')
    require(ended['exit_code'] == 0 and ended['stdout_closed'] is True
            and final['status'] == 'DATA192_FRESH_CPU_FULL_READBACK_AND_METADATA_PASS',
            'Closed successful cloud reader outcome required')
    require(accepted['final'] == final and accepted['verifier_release'] == terminal['release'],
            'Cloud outcome and host acceptance differ')
    for key in ('endpoint', 'notebook_uuid'):
        require(final[key] == owned[key] == terminal['release'][key], 'Verifier identity differs')
    require(final['remote_boot_id'] == ended['child']['boot_id']
            and final['remote_boot_id'] != source['remote_boot_id']
            and final['endpoint'] != source['endpoint']
            and intent['requested_epoch'] > source_terminal['release']['absence_observed_epoch'],
            'Fresh CPU and after-release independence not established')
    require(final['producer_release'] == source_terminal['release']
            and source_terminal['release']['status'] == 'RELEASE_CONFIRMED', 'Original release proof differs')
    require(final['first_part_verified'] is True and final['independent_CPU'] is True
            and all(final[k] == 0 for k in ('actual_native_calls', 'actual_model_calls',
                                           'actual_training_updates', 'original_objects_written')),
            'Reader exceeded its scientific scope')
    ref = final['artifact']
    require(ref == source['artifact'] and ref['transport_schema'] == SCHEMA, 'Original data transport differs')
    validate(ref)
    proof = final['full_readback']
    require(proof['status'] == 'SAVED_TAR_ALL_PARTS_FULL_SHA_AND_METADATA_RECOVERED'
            and proof['verified_parts'] == len(ref['parts']) == 41
            and proof['bytes'] == ref['artifact']['bytes']
            and proof['sha256'] == ref['artifact']['sha256'], 'Incomplete full artifact readback')
    transport = read(run/'RETURN_BUNDLE_READBACK.json')
    for name, entry in transport['files'].items():
        p = returned/name; p.resolve().relative_to(returned)
        require(p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256'], 'Returned metadata changed')
    meta = returned/'SCIENTIFIC_METADATA'
    for part in ref['parts']:
        name = 'SCIENTIFIC_METADATA/PART_'+str(part['index']).zfill(4)+'.json'
        require(name in transport['files'], 'Per-part independent evidence not returned')
        require(read(returned/name) == {k: part[k] for k in ('index', 'bytes', 'sha256')},
                'Independent per-part SHA receipt differs')
    manifest_path, admission_path = meta/'manifest.json', meta/'ADMISSION_RECEIPT.json'
    manifest, admission = read(manifest_path), read(admission_path)
    require(admission == final['admission'] == source['compute_result']['receipt'],
            'Original admission receipt content differs')
    require(sha(manifest_path) == admission['manifest_sha256'] == proof['manifest_sha256']
            and sha(admission_path) == proof['admission_sha256'], 'Original metadata byte identity differs')
    require(manifest['schema'] == 'doastra.round2.portable.v1'
            and manifest['contract_id'] == digest({k: v for k, v in manifest.items() if k != 'contract_id'})
            and len(manifest['episodes']) == 96, 'Portable manifest identity differs')
    require(admission['status'] == 'PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS'
            and [admission[k] for k in ('registered', 'new_attempted', 'new_raw_audited', 'old_raw_audited', 'selected', 'base')]
            == [192, 32, 32, 112, 96, 24], 'Original scientific selection differs')
    require(manifest['data']['normalization_sha256'] == digest(manifest['stats']) == admission['normalization_sha256'],
            'Base24 statistics changed')
    selected = next(a for a in manifest['assets'] if a['relative_path'] == admission['selection_asset'])
    require(selected['sha256'] == admission['selection_sha256'], 'Selection asset identity differs')
    provider = dict(ref, delivery_status='INDEPENDENT_FULL_READBACK_AND_BOTH_RELEASES_VERIFIED',
        manifest_sha256=sha(manifest_path), manifest_contract_id=manifest['contract_id'],
        normalization_sha256=admission['normalization_sha256'], selection_sha256=admission['selection_sha256'],
        pool_contract_id=admission['pool_contract_id'], collection_contract_id=admission['collection_contract_id'],
        post_release_readback_receipt=dict(path=(run/'FINAL_ACCEPTANCE.json').relative_to(ROOT).as_posix(),
            sha256=sha(run/'FINAL_ACCEPTANCE.json'), status=accepted['status'], location='FRESH_INDEPENDENT_CPU',
            verifier_VM_calls=1, original_objects_written=0),
        original_scientific_receipt_bytes_preserved=True, formal_training_started=False)
    return manifest_path, admission_path, provider


def publish(run):
    manifest, admission, provider = check(run)
    if TARGET.exists():
        require((TARGET/'manifest.json').read_bytes() == manifest.read_bytes()
                and (TARGET/'ADMISSION_RECEIPT.json').read_bytes() == admission.read_bytes()
                and read(TARGET/'DATASET_PROVIDER_REF.json') == provider, 'Existing delivery differs; no overwrite')
        return dict(status='IDENTICAL_VERIFIED_DELIVERY_ALREADY_PRESENT', path=str(TARGET))
    stage = TARGET.parent/('.data192_cloud_verified_' + uuid.uuid4().hex)
    stage.resolve().relative_to(ROOT); TARGET.resolve().relative_to(ROOT)
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, stage/'manifest.json'); shutil.copyfile(admission, stage/'ADMISSION_RECEIPT.json')
    with (stage/'DATASET_PROVIDER_REF.json').open('x', encoding='utf8') as stream:
        json.dump(provider, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.rename(stage, TARGET)
    return dict(status='VERIFIED_DATASET_THREE_FILES_PUBLISHED', path=str(TARGET),
                proof_location='FRESH_INDEPENDENT_CPU_AFTER_PRODUCER_RELEASE',
                sha256={p.name: sha(p) for p in TARGET.iterdir() if p.is_file()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True)
    a = p.parse_args(); print(json.dumps(publish(a.run)))
