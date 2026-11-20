"""Import the exact2750 capsule from a separately verified failure container.

No fabricated PAUSED state or original checkpoint-provider receipt is created.
The import directory stays outside the successor's provider-managed checkpoints.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def import_original(container,target,binding):
    container,target=Path(container),Path(target)
    provider=binding['failure_backup_provider'];expected=binding['original_capsule']
    if (provider['tier']!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or provider['file_id']!='1oZZAEkhI1DJ8lHFUOMdTzRO7mmcdpcK2'
            or provider['sha256']!='009a0128a85056c9081b9c85cc69650f42c483a79026fa68a17814299acd484e'
            or provider['bytes']!=619018240):raise ValueError('Exact verified failure container required')
    if sha(container)!=provider['sha256'] or container.stat().st_size!=provider['bytes']:
        raise ValueError('Failure container bytes differ')
    target.mkdir(parents=True,exist_ok=False)
    imported=target/'imported_checkpoint';imported.mkdir()
    inner=imported/'original_checkpoint_archive.tar'
    with tarfile.open(container,'r:') as outer:
        matches=[m for m in outer.getmembers() if m.name=='original_checkpoint_archive.tar']
        if len(matches)!=1 or not matches[0].isfile() or matches[0].size!=expected['archive_bytes']:
            raise ValueError('Unique original archive member required')
        with outer.extractfile(matches[0]) as src,inner.open('xb') as out:shutil.copyfileobj(src,out,8*1024**2)
    if sha(inner)!=expected['archive_sha256']:raise ValueError('Original archive SHA differs')
    with tarfile.open(inner,'r:') as archive:
        members=archive.getmembers()
        if len(members)!=3 or any(not m.isfile() for m in members):raise ValueError('Three regular original members required')
        raw={name:archive.extractfile(name).read() for name in ('RUN.json','FINAL_COMMITTED.json')}
        for name,value in raw.items():
            if hashlib.sha256(value).hexdigest()!=expected['metadata_sha256'][name]:
                raise ValueError('Original metadata bytes differ')
        run=json.loads(raw['RUN.json']);receipt=json.loads(raw['FINAL_COMMITTED.json']);name=receipt['object']
        if (run['item']!=dict(id='96_7102',dose=96,seed=7102) or run['mode_family']!='formal'
                or run['identity']!=expected['identity'] or run['training_contract_id']!=binding['training_contract_id']
                or receipt['identity']!=run['identity'] or receipt['step']!=2750 or receipt['status']!='COMMITTED'
                or receipt['sha256']!=expected['checkpoint_sha256'] or receipt['bytes']!=expected['checkpoint_bytes']
                or PurePosixPath(name).name!=name or not name.endswith('.pt')
                or {m.name for m in members}!={name,'RUN.json','FINAL_COMMITTED.json'}):
            raise ValueError('Exact original scientific/capsule identity differs')
        member=archive.getmember(name)
        if member.size!=receipt['bytes']:raise ValueError('Capsule length differs')
        obj=imported/name
        with archive.extractfile(member) as src,obj.open('xb') as out:shutil.copyfileobj(src,out,8*1024**2)
        if sha(obj)!=receipt['sha256']:raise ValueError('Capsule SHA differs; partial import preserved')
    local=imported/(name[:-3]+'.COMMITTED.json')
    local.write_bytes(raw['FINAL_COMMITTED.json']);(target/'RUN.json').write_bytes(raw['RUN.json'])
    proof=dict(status='FAILURE_CONTAINER_CAPSULE_IMPORTED_NOT_MODEL_RESTORED',step=2750,
        identity=run['identity'],checkpoint=str(local.resolve()),failure_backup_provider=provider,
        original_archive_sha256=sha(inner),original_checkpoint_sha256=sha(obj),
        original_metadata_sha256=expected['metadata_sha256'],binding_sha256=hashlib.sha256(
            json.dumps(binding,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        synthetic_pause_written=False,original_provider_receipt_created=False,
        original_publication='UNKNOWN',model_loads=0,new_optimizer_updates=0)
    with (target/'PERSISTENCE_FAILURE_IMPORT.json').open('x',encoding='utf8') as out:
        json.dump(proof,out,indent=2);out.write('\n')
    return proof
