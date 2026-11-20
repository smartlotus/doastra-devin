"""Separate final-provider TAR identity from its original checkpoint identity."""
from pathlib import Path
import os
import shutil
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, inside, atomic


def bound_asset(root, ref):
    path=inside(root,ref['path'])
    if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
        raise ValueError('Original model metadata bytes differ')
    return path


def validate_provider(root, source):
    model=read(bound_asset(root,source['manifest']))
    ref=read(bound_asset(root,source['provider']))
    receipt=read(bound_asset(root,source['receipt']))
    if (model.get('schema')!='doastra.pusht.act-final.v1'
            or model.get('status')!='FINAL_5000_PROVIDER_VERIFIED'
            or tuple(model.get(k) for k in ('model_id','dose','seed','step'))!=('96_7101',96,7101,5000)
            or ref.get('schema')!='doastra.pusht.final-provider.v1' or ref.get('step')!=5000
            or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or ref.get('format')!='tar'
            or receipt.get('schema')!='doastra.round2.checkpoint.v1'
            or receipt.get('status')!='COMMITTED' or receipt.get('step')!=5000):
        raise ValueError('Original final5000 archive metadata required')
    if (model['provider_ref_sha256']!=source['provider']['sha256']
            or model['final_receipt_sha256']!=source['receipt']['sha256']
            or model['final_receipt_asset']['sha256']!=source['receipt']['sha256']
            or model['final_receipt_asset']['bytes']!=source['receipt']['bytes']
            or any(v!=source['checkpoint_identity'] for v in (model['identity'],ref['identity'],receipt['identity']))):
        raise ValueError('Original metadata identity chain differs')
    for field,model_key in (('sha256','checkpoint_sha256'),('bytes','checkpoint_bytes')):
        expected=source['checkpoint'][field]
        if model[model_key]!=expected or ref[model_key]!=expected or receipt[field]!=expected:
            raise ValueError('Archive checkpoint member identity differs')
    member=ref['checkpoint_member']
    if (not isinstance(member,str) or Path(member).name!=member or '\\' in member or '/' in member
            or ':' in member or member in ('','.','..','FINAL_COMMITTED.json','RUN.json','TERMINAL.json')
            or receipt['object']!=member):
        raise ValueError('Plain original checkpoint member required')
    if not ref.get('file_id') or type(ref.get('bytes')) is not int or ref['bytes']<=ref['checkpoint_bytes']:
        raise ValueError('Full provider archive reference required')
    return model,ref,receipt


def restore_checkpoint(root,source,download,get,work):
    """get performs the existing bounded, credential-aware full-SHA provider GET."""
    root=Path(root).resolve();work=Path(work).resolve()
    model,ref,receipt=validate_provider(root,source)
    if download!=ref:raise ValueError('Download must bind the original TAR provider receipt')
    dest=inside(root,source['checkpoint']['path'])
    if dest.exists():raise FileExistsError('Fresh checkpoint destination required')
    work.mkdir(parents=True,exist_ok=False)
    archive=work/'final5000.tar';get(ref,archive)
    if archive.stat().st_size!=ref['bytes'] or sha(archive)!=ref['sha256']:
        raise ValueError('Full provider TAR identity differs')
    member=ref['checkpoint_member'];expected={member,'FINAL_COMMITTED.json','RUN.json','TERMINAL.json'}
    with tarfile.open(archive) as tf:
        members=tf.getmembers()
        if len(members)!=4 or {m.name for m in members}!=expected or any(not m.isfile() for m in members):
            raise ValueError('Exactly four regular original archive members required')
        for m in members:
            if m.size<0 or m.size>ref['bytes']:raise ValueError('Invalid member size')
            with tf.extractfile(m) as src,(work/m.name).open('xb') as out:
                shutil.copyfileobj(src,out,8*1024**2)
    for name,row in [('FINAL_COMMITTED.json',source['receipt']),('RUN.json',model['run_asset']),
                     ('TERMINAL.json',model['terminal_asset']), (member,source['checkpoint'])]:
        path=work/name
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Extracted original member differs: '+name)
    run=read(work/'RUN.json');terminal=read(work/'TERMINAL.json')
    if (run['identity']!=model['identity'] or run['training_contract_id']!=model['training_contract_id']
            or terminal['identity']!=model['identity'] or terminal['training_contract_id']!=model['training_contract_id']
            or terminal['status']!='COMPLETE_FIXED_FINAL' or terminal['step']!=5000):
        raise ValueError('Original training completion differs')
    dest.parent.mkdir(parents=True,exist_ok=True)
    os.link(work/member,dest)  # Same-filesystem no-overwrite; retains the verified original.
    result=dict(status='ORIGINAL_FINAL_TAR_AND_CAPSULE_VERIFIED_NOT_MODEL_LOADED',
        archive_sha256=ref['sha256'],archive_bytes=ref['bytes'],provider_file_id=ref['file_id'],
        checkpoint_sha256=source['checkpoint']['sha256'],checkpoint_bytes=source['checkpoint']['bytes'],
        checkpoint_member=member,model_id='96_7101',step=5000)
    atomic(work/'RESTORED.json',result)
    return result
