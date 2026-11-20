"""One private upload of missing MX original data; never allocate a runtime."""
import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

from .environment import CONTRACT_SHA,read,sha
from .restore_native import save
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/mx_kaggle_20261025/data_dataset001'
SOURCE=ROOT/'.runtime/pi0_data_restore_20261025_001'
PACKET=ROOT/'.runtime/mx_kaggle_20261025/mounted005/cold'
REF='lotus30/doastra-mx-original-training-data-20261025-v1'
NAME='dataset.tar.bin'


def expected():
    if sha(PACKET/'MX_CONTRACT.json')!=CONTRACT_SHA:raise ValueError('Original contract differs')
    contract=read(PACKET/'MX_CONTRACT.json');ref=contract['data_provider']
    provider_path=PACKET/ref['path']
    if provider_path.stat().st_size!=ref['bytes'] or sha(provider_path)!=ref['sha256']:
        raise ValueError('Original provider identity differs')
    provider=read(provider_path)
    return {NAME:{k:provider['artifact'][k] for k in ('bytes','sha256')},
            'descriptor.json':{k:provider['descriptor'][k] for k in ('bytes','sha256')}}


def verify(path,ref):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
        raise ValueError('Original data bytes differ')


def payload(directory,name,ref):
    """Read every payload byte, retaining a provider ZIP without another copy."""
    path=directory/name
    if path.is_file():
        verify(path,ref)
        return dict(kind='raw',path=name,bytes=path.stat().st_size,sha256=sha(path))
    path=directory/(name+'.zip')
    if path.is_symlink() or not path.is_file():raise ValueError('Provider payload missing')
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist()
        if len(members)!=1 or members[0].filename!=name or members[0].file_size!=ref['bytes']:
            raise ValueError('Unexpected provider compression envelope')
        count=0;digest=hashlib.sha256()
        with archive.open(members[0]) as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):
                count+=len(block)
                if count>ref['bytes']:raise ValueError('Provider payload exceeds original bytes')
                digest.update(block)
        if count!=ref['bytes'] or digest.hexdigest()!=ref['sha256']:
            raise ValueError('Provider ZIP payload bytes differ')
    return dict(kind='zip',path=path.name,bytes=path.stat().st_size,sha256=sha(path),member=name)


def create(api):
    refs=expected()
    # Full source verification precedes the single immutable create attempt.
    for name,source in [(NAME,SOURCE/'dataset.tar'),('descriptor.json',SOURCE/'descriptor.json')]:verify(source,refs[name])
    BASE.mkdir(parents=True,exist_ok=False);packet=BASE/'packet';packet.mkdir()
    for name,source in [(NAME,SOURCE/'dataset.tar'),('descriptor.json',SOURCE/'descriptor.json')]:
        os.link(source,packet/name)
    save(packet/'dataset-metadata.json',dict(id=REF,title='MX Original Training Data 20261025 V1',licenses=[dict(name='other')]))
    save(BASE/'INTENT.json',dict(dataset_ref=REF,version=1,private=True,files=refs,
        contract_sha256=CONTRACT_SHA,automatic_replay=False,GPU_calls=0))
    private_temp=BASE/'temporary';private_temp.mkdir();old_temp=tempfile.tempdir;original=api.with_retry
    tempfile.tempdir=str(private_temp.resolve())
    def once(func,*args,**kwargs):
        if getattr(func,'__name__',None)=='create_dataset':return original(func,max_retries=1)
        return original(func,*args,**kwargs)
    api.with_retry=once
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response=api.dataset_create_new(str(packet),public=False,quiet=True,convert_to_csv=False,dir_mode='skip').to_dict()
        save(BASE/'CREATE_RESPONSE.json',response)
        if response.get('error') or str(response.get('status','')).lower() in ('error','failed'):
            return dict(status='CREATE_REJECTED_RECONCILE_ONLY',dataset_ref=REF)
        return dict(status='CREATE_RETURNED_INDEX_AND_BYTES_PENDING',dataset_ref=REF)
    except BaseException as error:
        save(BASE/'CREATE_ERROR.json',dict(status='UNKNOWN_RECONCILE_ONLY',error_type=type(error).__name__))
        raise
    finally:tempfile.tempdir=old_temp;api.with_retry=original


def reconcile(api):
    refs=expected();intent=read(BASE/'INTENT.json')
    if (intent['dataset_ref']!=REF or intent['version']!=1 or intent['private'] is not True
            or intent['files']!=refs or intent['contract_sha256']!=CONTRACT_SHA):
        raise ValueError('Original data create intent differs')
    if metadata(api,REF)!=dict(private=True,version=1):raise ValueError('Private exact version1 required')
    actual=indexed_files(api,REF+'/1')
    if actual!={k:v['bytes'] for k,v in refs.items()}:
        return dict(status='INDEX_PENDING_NO_GPU',dataset_ref=REF+'/1',indexed_files=len(actual))
    receipt=BASE/'READBACK.json'
    if receipt.exists():
        result=read(receipt);attempt=(ROOT/result['readback']).resolve()
        if (result['dataset_ref']!=REF+'/1' or result['files']!=refs or result['private'] is not True
                or result['status']!='PRIVATE_MX_DATA_VERSION1_INDEX_AND_BYTES_VERIFIED' or attempt.parent!=BASE.resolve()):
            raise ValueError('Retained data readback identity differs')
    else:
        # One retained full readback fits the current host. Do not start another
        # download if a previous incomplete attempt consumes its reserve.
        if shutil.disk_usage(BASE).free<sum(x['bytes'] for x in refs.values())+1024**3:
            raise ValueError('Insufficient full data readback plus 1GiB reserve')
        attempt=BASE/('readback-'+uuid.uuid4().hex);attempt.mkdir()
        for name,ref in refs.items():
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(REF+'/1',name,path=str(attempt),force=False,quiet=True,unzip=False)
        result=dict(status='PRIVATE_MX_DATA_VERSION1_INDEX_AND_BYTES_VERIFIED',dataset_ref=REF+'/1',
            files=refs,private=True,readback=attempt.relative_to(ROOT).as_posix(),
            contract_sha256=CONTRACT_SHA,GPU_calls=0,native_calls=0,optimizer_updates=0,formal_execution_admitted=False)
    containers={name:payload(attempt,name,ref) for name,ref in refs.items()}
    if receipt.exists() and result['containers']!=containers:raise ValueError('Retained container identity differs')
    result['containers']=containers
    if metadata(api,REF)!=dict(private=True,version=1):raise ValueError('Data version/privacy changed')
    if not receipt.exists():save(receipt,result)
    return result


def main():
    if sys.argv[1:] not in (['create'],['reconcile']):raise SystemExit('Use create or reconcile only')
    from research.kaggle_adapter_20261024.account import authenticated_api
    try:
        result=(create if sys.argv[1]=='create' else reconcile)(authenticated_api())
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as error:
        print(json.dumps(dict(status='RECONCILE_REQUIRED_NO_REPLAY',error_type=type(error).__name__)),flush=True)
        raise SystemExit(2)


if __name__=='__main__':main()
