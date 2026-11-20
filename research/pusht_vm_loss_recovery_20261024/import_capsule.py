"""Import verified original bytes into a fresh recovery directory, without a pause claim."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def import_original(archive, target, binding, acceptance, metadata):
    """Caller freezes binding/acceptance hashes; no provider calls or model loading here."""
    archive,target=Path(archive),Path(target)
    reference=binding['reference'];expected=binding['expected']
    if (acceptance['status']!='ACT_LOSS_INDEPENDENT_CAPSULE_READBACK_RELEASED'
            or acceptance['release']['status']!='RELEASE_CONFIRMED'):
        raise ValueError('Completed independent CPU audit and verifier release required')
    proof=acceptance['audit'];audit=proof['audit']
    if (proof['status']!='ACT_ORIGINAL_STEP250_FULL_SHA_PASS_NOT_RESTORED'
            or any(audit[key]!=reference[key] for key in ('file_id','bytes','sha256'))
            or audit['metadata_sha256']!=expected['metadata_sha256']
            or audit['producer_boot_id']!=expected['producer_boot_id']
            or audit['verifier_boot_id']==expected['producer_boot_id']
            or proof['original_absence']!=binding['original_absence']):
        raise ValueError('Original independently verified capsule binding differs')
    if archive.stat().st_size!=reference['bytes'] or sha(archive)!=reference['sha256']:
        raise ValueError('Actual downloaded full archive differs')
    if set(metadata)!={'RUN.json','FINAL_COMMITTED.json'}:
        raise ValueError('Exact original metadata required')
    for name,raw in metadata.items():
        if hashlib.sha256(raw).hexdigest()!=expected['metadata_sha256'][name]:
            raise ValueError('Original metadata bytes differ')
    run=json.loads(metadata['RUN.json']);receipt=json.loads(metadata['FINAL_COMMITTED.json'])
    if (run['item']!={'id':'96_7101','dose':96,'seed':7101} or receipt['step']!=250
            or run['training_contract_id']!=expected['training_contract_id']
            or run['identity']!=receipt['identity'] or receipt['status']!='COMMITTED'
            or run['mode_family']!='formal'):
        raise ValueError('Original model and scientific identity differ')
    name=receipt['object']
    if PurePosixPath(name).name!=name or not name.endswith('.pt'):
        raise ValueError('Checkpoint must be a single original filename')
    # Validate inventory before writing; tar extraction never interprets paths or links.
    with tarfile.open(archive,'r:') as source:
        members=source.getmembers()
        if (len(members)!=3 or {m.name for m in members}!=set(metadata)|{name}
                or any(not m.isfile() for m in members)):
            raise ValueError('Exactly three original regular members required')
        for key,raw in metadata.items():
            member=source.getmember(key)
            if member.size!=len(raw) or source.extractfile(member).read()!=raw:
                raise ValueError('Archive metadata and original retained bytes differ')
        member=source.getmember(name)
        if member.size!=receipt['bytes']:raise ValueError('Checkpoint member size differs')
        target.mkdir(parents=True,exist_ok=False)
        checkpoints=target/'checkpoints';checkpoints.mkdir()
        obj=checkpoints/name
        with source.extractfile(member) as stream,obj.open('xb') as output:
            for block in iter(lambda:stream.read(1024*1024),b''):output.write(block)
        if sha(obj)!=receipt['sha256']:
            raise ValueError('Checkpoint internal SHA differs; partial import retained')
    receipt_path=checkpoints/(name[:-3]+'.COMMITTED.json')
    receipt_path.write_bytes(metadata['FINAL_COMMITTED.json'])
    (target/'RUN.json').write_bytes(metadata['RUN.json'])
    # A new evidence reconstruction, never represented as the lost producer's receipt.
    provider=target/'provider';provider.mkdir()
    reconstructed=dict(reference,schema='doastra.pusht.checkpoint-provider.v1',
        status='PROVIDER_COMMITTED_READBACK_PASS',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
        format='tar',line='mainline',local_receipt_sha256=expected['metadata_sha256']['FINAL_COMMITTED.json'],
        local_receipt_status='COMMITTED',checkpoint_sha256=receipt['sha256'],
        checkpoint_bytes=receipt['bytes'],checkpoint_member=name,identity=receipt['identity'],step=250,
        provenance='RECONSTRUCTED_FROM_INDEPENDENT_CPU_FULL_SHA_AND_CURRENT_IMPORT',
        original_producer_provider_receipt_recovered=False)
    with (provider/(receipt_path.stem+'.PROVIDER.json')).open('x',encoding='utf8') as output:
        json.dump(reconstructed,output,indent=2,allow_nan=False)
    record=dict(status='ORIGINAL_CAPSULE_IMPORTED_NOT_MODEL_RESTORED',step=250,
        identity=run['identity'],archive=reference,checkpoint=str(receipt_path),
        original_absence=binding['original_absence'],original_release_confirmed=False,
        original_unpersisted_compute='UNKNOWN',last_observed_original_step=500,
        minimum_observed_updates_beyond_recovery_point=250,
        synthetic_pause_written=False,original_run_bytes_preserved=True,model_loads=0)
    with (target/'VM_LOSS_IMPORT.json').open('x',encoding='utf8') as output:
        json.dump(record,output,indent=2,allow_nan=False)
    return record
