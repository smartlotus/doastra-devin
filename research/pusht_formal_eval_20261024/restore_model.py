"""Restore one original final archive without model construction or provider writes."""
from pathlib import Path
import shutil
import tarfile
from .ledger import durable_new, read
from .models import sha, validate


def restore(root, directory, manifest_path, provider_path, shared, training, model_id, get):
    """get(ref, path) is the existing credential-bound full-SHA provider GET."""
    root=Path(root).resolve();target=(root/directory).resolve();target.relative_to(root)
    manifest_path=Path(manifest_path).resolve();provider_path=Path(provider_path).resolve()
    manifest_path.relative_to(root);provider_path.relative_to(root)
    manifest=read(manifest_path);provider=read(provider_path)
    if (manifest.get('model_id')!=model_id or manifest.get('step')!=5000
            or manifest.get('training_contract_id')!=training['contract_id']
            or sha(provider_path)!=manifest['provider_ref_sha256']
            or provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or provider.get('identity')!=manifest['identity']):
        raise ValueError('Original final provider binding required')
    member=provider['checkpoint_member']
    if not isinstance(member,str) or member in ('','.','..') or Path(member).name!=member or '\\' in member or '/' in member:
        raise ValueError('Checkpoint must be a plain member name')
    names={member,'FINAL_COMMITTED.json','RUN.json','TERMINAL.json'}
    if len(names)!=4:raise ValueError('Checkpoint name collides with metadata')
    if set(shared)!={'data_manifest','config','backbone'}:
        raise ValueError('Exact shared scientific assets required')
    target.mkdir(parents=True,exist_ok=False)
    durable_new(target/'RESTORE_INTENT.json',dict(model_id=model_id,provider_sha256=sha(provider_path)))
    archive=target/'final5000.tar';get(provider,archive)
    if archive.stat().st_size!=provider['bytes'] or sha(archive)!=provider['sha256']:
        raise ValueError('Downloaded final archive differs')
    with tarfile.open(archive) as stream:
        members=stream.getmembers()
        if len(members)!=4 or {v.name for v in members}!=names or any(not v.isfile() for v in members):
            raise ValueError('Exact four regular original members required')
        if any(v.size<0 or v.size>provider['bytes'] for v in members):
            raise ValueError('Invalid archive member size')
        for item in members:
            with stream.extractfile(item) as src, (target/item.name).open('xb') as dst:
                shutil.copyfileobj(src,dst,8*1024**2)
    for source,name in [(manifest_path,'MODEL_MANIFEST.json'),(provider_path,'CHECKPOINT_PROVIDER_REF.json')]:
        with source.open('rb') as src,(target/name).open('xb') as dst:shutil.copyfileobj(src,dst)
    paths=dict(model_manifest=target/'MODEL_MANIFEST.json',model_provider_ref=target/'CHECKPOINT_PROVIDER_REF.json',
        final_archive=archive,checkpoint=target/member,final_receipt=target/'FINAL_COMMITTED.json',
        training_run=target/'RUN.json',training_terminal=target/'TERMINAL.json')
    paths.update({key:(root/value).resolve() for key,value in shared.items()})
    bindings={key:dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=sha(path))
              for key,path in paths.items()}
    validate(root,bindings,training,model_id)
    durable_new(target/'RESTORED.json',dict(status='ORIGINAL_FINAL_RESTORED_NOT_MODEL_LOADED',bindings=bindings))
    return bindings
