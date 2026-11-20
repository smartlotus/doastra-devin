"""Offline Can R4 evidence reconciliation and exact-source migration package.

No provider imports, credentials, model calls, native calls or experiment dispatch.
The completed 3+1 qualification is never offered as a launchable work unit.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = 'reports/branch3_can_r2_20261020/'
READER = BASE + 'can_r4_cpu_readback_20261024_v4/'
PACKET = BASE + 'can_win_diag_r4_host_handoff/SCIENCE_PACKET_R2.json'
PACKET_SHA = '3da219e42f49a47f40fb0e61b4c0e08aee621714642bf0d711ba1fd03237473f'
CONTRACT = BASE + 'can_act_config_repair_v1/CONTRACT_CANDIDATE_R4.json'
COMBINED = READER + 'COMBINED_R4_ACCEPTANCE.json'
CPU = READER + 'attempt001/CPU_READBACK_ACCEPTANCE.json'
RELEASE = READER + 'attempt001/CONTROLLER_FINAL.json'
FINAL = READER + 'attempt001/FINAL_ACCEPTANCE.json'
PROOF = READER + 'attempt001/INDEPENDENT_FIVE_OBJECT_AUDIT.json'
COMPUTE = BASE + 'can_act_config_repair_owner_windows_v1/attempt001/CONTROLLER_FINAL.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def safe(root, rel):
    p = PurePosixPath(rel)
    if p.is_absolute() or '..' in p.parts or '\\' in rel or ':' in rel:
        raise ValueError('Unsafe relative path')
    target = (Path(root) / rel).resolve()
    target.relative_to(Path(root).resolve())
    return target


def reconcile(combined, cpu, release, compute):
    if combined['status'] != 'CAN_ACT3PLUS1_STREAMED_INDEPENDENT_PROVIDER_PASS' or combined['success'] is not True:
        raise ValueError('Original combined acceptance not PASS')
    counts = combined['actual_counts']
    expected = dict(actual_optimizer_updates=4, actual_torch_saves=5, actual_torch_loads=7,
                    native_calls=0, behavior_evaluation=0)
    if any(counts.get(k) != v for k, v in expected.items()) or combined['logical_final_step'] != 3:
        raise ValueError('Consumed qualification counters changed')
    audit = cpu['audit']
    if audit['status'] != 'CAN_FIVE_CAPSULES_FRESH_CPU_FULL_SHA_PASS':
        raise ValueError('Independent reader did not pass')
    if any(audit[k] != 0 for k in ('model_calls', 'native_calls', 'optimizer_updates', 'torch_loads', 'original_objects_written')):
        raise ValueError('Reader was not read-only')
    refs = list(combined['confirmed_generations'].values())
    seen = audit['verified']
    keys = ('file_id', 'generation', 'bytes', 'sha256')
    if len(refs) != 5 or len(seen) != 5 or len({r['file_id'] for r in refs}) != 5:
        raise ValueError('Five distinct original capsules required')
    if {tuple(r[k] for k in keys) for r in refs} != {tuple(r[k] for k in keys) for r in seen}:
        raise ValueError('Reader object identity mismatch')
    gpu = compute['release']
    if gpu['status'] != 'RELEASE_CONFIRMED' or compute['actual_optimizer_updates'] != 4:
        raise ValueError('Original compute closeout missing')
    if audit['original_GPU_release_epoch'] != gpu['absence_observed_epoch']:
        raise ValueError('GPU release binding differs')
    for r in seen:
        if r['full_provider_readback'] is not True or r['started_epoch'] <= gpu['absence_observed_epoch']:
            raise ValueError('Readback not independent after GPU release')
    terminal = release['release']
    if release['error'] is not None or terminal['status'] != 'RELEASE_CONFIRMED':
        raise ValueError('Reader closeout not confirmed')
    if any(terminal[k] != audit[k] for k in ('endpoint', 'notebook_uuid')):
        raise ValueError('Reader release identity differs')
    if terminal['absence_observed_epoch'] < audit['completed_epoch']:
        raise ValueError('Reader release predates completion')
    return dict(status='LOCAL_ORIGINAL_RECEIPT_RECONCILIATION_PASS', counts=counts,
                logical_step=3, training_qualification_remaining_updates=0,
                original_compute_error=compute['error'], confirmed_generations=combined['confirmed_generations'],
                student='NOT_MEASURED', formal_PH_conversion_episodes=0,
                raw_capsules_rehashed_this_run=False, new_native_calls=0, new_optimizer_updates=0)


def inspect(root=ROOT):
    root = Path(root)
    if sha(root / PACKET) != PACKET_SHA:
        raise ValueError('Pinned native science packet changed')
    packet = read(root / PACKET)
    refs = {PACKET: PACKET_SHA}
    for key in ('parent_frozen_contract', 'science_snapshot', 'source_template'):
        item = packet[key]
        refs[item['path']] = item['sha256']
    refs.update(packet['source_files'])
    for item in packet['public_auxiliary'].values():
        refs[item['path']] = item['sha256']
    # Preserve the actual completed training implementation as a reference,
    # without exposing its already-consumed work unit as runnable.
    for asset in read(root / CONTRACT)['assets']:
        if asset['path'].startswith('source/extensions/can_r2/'):
            refs['.runtime/can_act_config_repair_v1/unit_r4/' + asset['path']] = asset['sha256']
    for rel, digest in refs.items():
        if sha(safe(root, rel)) != digest:
            raise ValueError('Original source identity mismatch: ' + rel)
    parent = read(root / packet['parent_frozen_contract']['path'])
    projection = read(root / packet['science_snapshot']['path'])
    if any(parent.get(k) != v for k, v in projection.items()):
        raise ValueError('Original science projection mismatch')
    result = reconcile(*(read(root / x) for x in (COMBINED, CPU, RELEASE, COMPUTE)))
    combined = read(root / COMBINED)
    if sha(root / FINAL) != combined['cpu_acceptance_sha256']:
        raise ValueError('CPU acceptance byte binding differs')
    final, proof = read(root / FINAL), read(root / PROOF)
    if (final['status'] != 'CAN_R4_INDEPENDENT_FIVE_CAPSULE_READBACK_RELEASED'
            or final['release']['status'] != 'RELEASE_CONFIRMED'
            or proof['small_provider_proof_verified'] is not True
            or proof['proof'] != read(root / CPU)['audit']):
        raise ValueError('Independent final proof differs')
    metadata_base = '.runtime/can_act_config_repair_owner_windows_v1/private/attempt001/closed_result_metadata/'
    for rel, digest in combined['metadata_sha256'].items():
        path = safe(root, metadata_base + rel)
        if sha(path) != digest:
            raise ValueError('Retained compute metadata differs: ' + rel)
    result['retained_compute_metadata_verified'] = len(combined['metadata_sha256'])
    for rel in (COMBINED, CPU, RELEASE, FINAL, PROOF, COMPUTE, CONTRACT,
                BASE + 'can_act_config_repair_v1/RESOURCE_SCOPE_CONSUMPTION_R4.json'):
        refs[rel] = sha(root / rel)
    return packet, result, refs


def verify_capsule(path, generation, root=ROOT):
    """Verify already-local bytes without torch.load or network retrieval."""
    _, result, _ = inspect(root)
    ref = result['confirmed_generations'][generation]
    if Path(path).stat().st_size != ref['bytes'] or sha(path) != ref['sha256']:
        raise ValueError('Local capsule bytes differ from original confirmed generation')
    return dict(generation=generation, sha256=ref['sha256'], bytes=ref['bytes'],
                tensor_restore_tested=False, optimizer_updates=0)


def build(output, root=ROOT):
    packet, result, refs = inspect(root)
    output = Path(output).resolve()
    output.relative_to((Path(root) / 'reports/can_kaggle_20261026').resolve())
    output.mkdir(parents=True, exist_ok=False)
    members = {}
    for rel, digest in refs.items():
        name = ('source/' if rel in packet['source_files'] else 'reference/') + rel
        raw = safe(root, rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Input changed while packaging')
        members[name] = raw
    manifest = {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for name, raw in members.items()}
    archive = output / 'CAN_SOURCE_EVIDENCE.tar'
    with tarfile.open(archive, 'x') as tf:
        for name, raw in sorted(members.items()):
            info = tarfile.TarInfo(name); info.size = len(raw); info.mode = 0o444
            tf.addfile(info, io.BytesIO(raw))
    plan = dict(status='OFFLINE_PACKAGE_ONLY_NOT_ADMITTED', launchable=False,
                original_native_entry=packet['remote'], original_native_workload=packet['workload'],
                storage_interface=packet['storage']['source_file'], credential_schema=packet['credential_schema'],
                qualification_remaining_updates=0, input_refs=packet['input_refs'],
                blockers=['Kaggle-specific shared lifecycle/private short-access binding absent',
                          'Original /content runtime layout and Linux CPython 3.13 environment not validated on Kaggle',
                          'Native eligibility must reconcile historical diagnostic attempts; no old closed run replay',
                          'Formal PH data/action qualification absent; no formal training admission'],
                original_training_entry='extensions/can_r2/min_train_v1/worker.py',
                training_entry_state='COMPLETED_3PLUS1_DO_NOT_REPLAY')
    for name, value in [('INPUT_SHA256.json', refs), ('MEMBERS.json', manifest),
                        ('RECONCILIATION.json', result), ('DEPLOYMENT_PLAN.json', plan)]:
        with (output / name).open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2); f.write('\n')
    return dict(output=str(output), archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
                members=len(members), launchable=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--capsule', type=Path)
    p.add_argument('--generation', choices=['step0', 'step1', 'step2', 'step3', 'replay-step3'])
    args = p.parse_args()
    if args.capsule:
        if not args.generation: p.error('--generation is required with --capsule')
        value = verify_capsule(args.capsule, args.generation)
    elif args.output:
        value = build(args.output)
    else:
        _, value, _ = inspect()
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
