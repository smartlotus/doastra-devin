"""Build a new bounded recovery packet while preserving original ACT bytes."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/pusht_persistence_recovery_20261024'
TASK = 'PUSHT-FORMAL-ACT-PERSISTENCE-RECOVERY-20261024'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def prepare():
    source = ROOT / 'reports/pusht_vm_loss_recovery_20261024/package001/SOURCE_PACKET.tar'
    assert sha(source.read_bytes()) == '0901cdf02f29143bbcf0b7859800f918880e65c91c6b6244bc02a726fba0a209'
    with tarfile.open(source) as archive:
        assert all(m.isfile() for m in archive.getmembers())
        original = {m.name: archive.extractfile(m).read() for m in archive.getmembers()}
    manifest = json.loads(original['PACKET_MANIFEST.json'])
    for name, spec in manifest.items():
        assert len(original[name]) == spec['bytes'] and sha(original[name]) == spec['sha256']
    entries = {name: raw for name, raw in original.items()
               if name.startswith(('formal/', 'research/'))}
    evidence = {}
    def add(name, raw):
        entries['recovery/' + name] = raw
        evidence[name] = sha(raw)
    for name in ('import_capsule.py', 'fresh_qualification.py', 'recovery_worker.py'):
        add(name, Path(__file__).with_name(name).read_bytes())
    add('CAPSULE_BINDING.json', (REPORT / 'CAPSULE_BINDING_001.json').read_bytes())
    add('ORIGINAL_VM_RECHECK.json', (REPORT / 'ORIGINAL_VM_RECHECK_001.json').read_bytes())
    returned = ROOT / 'reports/pusht_vm_loss_recovery_20261024/gpu001/recovery002/RETURNED/outputs/deliverables/pusht_formal_act_20261022'
    for model in ('24_7101', '96_7101', '24_7102'):
        for name in ('MODEL_MANIFEST.json', 'CHECKPOINT_PROVIDER_REF.json', 'FINAL_COMMITTED.json', 'RUN.json', 'TERMINAL.json'):
            add('completed_models/' + model + '/' + name, (returned / model / name).read_bytes())
    contract = json.loads(entries['formal/FORMAL_EXECUTION_CONTRACT.json'])
    scope = dict(task_id=TASK, owner_thread='01a1697a-601b-7c50-bc59-0cda4d940adf',
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; direct user single-chat resource control',
        purpose='Finish registered dose/seed comparison after persistence failure and VM disappearance',
        original_training_contract_id=contract['contract_id'],
        original_manifest_sha256=sha(entries['formal/manifest.json']),
        logical_final_updates=20000, logical_start_updates=17750,
        max_new_formal_updates=2250, fresh_qualification_updates=3,
        original_release_confirmed=False, historical_uncommitted_compute='UNKNOWN',
        prior_physical_formal_updates_lower_bound=18000,
        prior_physical_qualification_updates_lower_bound=3,
        hardware='T4', max_new_assignments=1, replacement_attempts=0,
        user_time_cap='NO_USER_CAP', user_CU_cap='NO_USER_CAP',
        model_order=['24_7101', '96_7101', '24_7102', '96_7102'],
        decisions=[dict(model=m, action='verify_final_no_retrain') for m in ('24_7101','96_7101','24_7102')] +
                  [dict(model='96_7102', action='restore2750_continue5000', updates=2250)],
        evidence_sha256=evidence,
        stops=['STOP at full optimizer boundary', 'platform mismatch before qualification',
               'uncertain publication stops; no automatic replay', 'no replacement allocation in this scope'])
    entries['recovery/RECOVERY_SCOPE.json'] = encoded(scope)
    entries['PACKET_MANIFEST.json'] = encoded({n: dict(bytes=len(v), sha256=sha(v)) for n,v in entries.items()})
    folder = REPORT / 'package001'
    folder.mkdir(exist_ok=False)
    target = folder / 'SOURCE_PACKET.tar'
    with tarfile.open(target, 'w') as archive:
        for name, raw in sorted(entries.items()):
            info = tarfile.TarInfo(name); info.size = len(raw); info.mode = 0o644
            archive.addfile(info, io.BytesIO(raw))
    with tarfile.open(target) as archive:
        assert set(archive.getnames()) == set(entries)
        for name, raw in entries.items():
            assert archive.extractfile(name).read() == raw
    (folder / 'RECOVERY_SCOPE.json').write_bytes(entries['recovery/RECOVERY_SCOPE.json'])
    result = dict(status='PACKET_BUILT_COLD_VALIDATION_PENDING', source_packet_path=target.relative_to(ROOT).as_posix(),
        source_packet_sha256=sha(target.read_bytes()), bytes=target.stat().st_size,
        recovery_scope_sha256=sha(entries['recovery/RECOVERY_SCOPE.json']),
        original_deployment_manifest_unchanged=True, source_members_verified=len(entries)-1,
        new_GPU_allocations=0)
    (folder / 'PREPARED.json').write_bytes(encoded(result))
    return result


if __name__ == '__main__':
    print(json.dumps(prepare()))
