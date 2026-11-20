"""Publish the already verified native archive once as a private Kaggle input."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

from .environment import ARCHIVES, sha, read
from .restore_native import ROOT, ATTEMPT, FILE_ID, save
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files

BASE=ROOT/'.runtime/mx_kaggle_20261025/native_dataset001'
REF='lotus30/doastra-mx-native-environment-20261025-v1'
NAME='native.tar.bin'  # Keep original TAR bytes; prevent provider auto-extraction.


def validate():
    ref=ARCHIVES['native'];source=ATTEMPT/'native.tar';proof=read(ATTEMPT/'READBACK.json')
    if (proof['status']!='ORIGINAL_NATIVE_ARCHIVE_FULL_BYTES_VERIFIED' or proof['file_id']!=FILE_ID
            or any(proof[k]!=ref[k] for k in ('sha256','bytes'))
            or source.stat().st_size!=ref['bytes'] or sha(source)!=ref['sha256']):
        raise ValueError('Original native provider readback required')
    return ref,source


def create(api):
    ref,source=validate()
    BASE.mkdir(parents=True,exist_ok=False)
    packet=BASE/'packet';packet.mkdir()
    shutil.copyfile(source,packet/NAME)
    if sha(packet/NAME)!=ref['sha256']:raise ValueError('Upload copy differs')
    save(packet/'NATIVE_INPUT.json',dict(schema='mx.original-native-input.v1',source_file_id=FILE_ID,
        archive_name=NAME,**ref,model_calls=0,native_calls=0))
    save(packet/'dataset-metadata.json',dict(id=REF,title='MX Original Native Environment 20261025 V1',licenses=[dict(name='other')]))
    expected={name:dict(bytes=(packet/name).stat().st_size,sha256=sha(packet/name)) for name in (NAME,'NATIVE_INPUT.json')}
    save(BASE/'INTENT.json',dict(dataset_ref=REF,version=1,private=True,files=expected,automatic_replay=False))
    private_temp=BASE/'temporary';private_temp.mkdir()
    old_temp=tempfile.tempdir
    tempfile.tempdir=str(private_temp.resolve())
    original=api.with_retry
    def once(func,*args,**kwargs):
        if getattr(func,'__name__',None)=='create_dataset':return original(func,max_retries=1)
        return original(func,*args,**kwargs)
    api.with_retry=once
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response=api.dataset_create_new(str(packet),public=False,quiet=True,convert_to_csv=False,dir_mode='skip').to_dict()
        save(BASE/'CREATE_RESPONSE.json',response)
        if response.get('error') or str(response.get('status','')).lower() in ('error','failed'):
            return dict(status='CREATE_REJECTED_NO_RETRY',dataset_ref=REF)
        return dict(status='CREATE_RETURNED_INDEX_AND_BYTES_PENDING',dataset_ref=REF)
    except BaseException as error:
        save(BASE/'CREATE_ERROR.json',dict(status='UNKNOWN_RECONCILE_ONLY',error_type=type(error).__name__))
        raise
    finally:
        api.with_retry=original
        tempfile.tempdir=old_temp


def reconcile(api):
    validate();intent=read(BASE/'INTENT.json')
    if intent['dataset_ref']!=REF or intent['private'] is not True or intent['version']!=1:
        raise ValueError('Original private create intent required')
    if metadata(api,REF)!=dict(private=True,version=1):raise ValueError('Private exact version1 required')
    expected=intent['files']
    if expected[NAME]!=ARCHIVES['native'] or set(expected)!={NAME,'NATIVE_INPUT.json'}:
        raise ValueError('Original archive upload intent changed')
    actual=indexed_files(api,REF+'/1')
    if actual!={k:v['bytes'] for k,v in expected.items()}:
        return dict(status='INDEX_PENDING_NO_GPU',dataset_ref=REF+'/1',indexed_files=len(actual))
    receipt=BASE/'READBACK.json'
    if receipt.exists():
        retained=read(receipt)
        attempt=(ROOT/retained['readback']).resolve()
        if (retained['status']!='PRIVATE_NATIVE_VERSION1_INDEX_AND_BYTES_VERIFIED'
                or retained['dataset_ref']!=REF+'/1' or retained['files']!=expected
                or retained['private'] is not True or attempt.parent!=BASE.resolve()):
            raise ValueError('Retained readback identity differs')
        for name,ref in expected.items():
            path=attempt/name
            if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
                raise ValueError('Retained readback bytes differ; do not overwrite')
        if metadata(api,REF)!=dict(private=True,version=1):raise ValueError('Native input version/privacy changed')
        return retained
    attempt=BASE/('readback-'+uuid.uuid4().hex);attempt.mkdir()
    for name,ref in expected.items():
        with contextlib.redirect_stdout(io.StringIO()):
            api.dataset_download_file(REF+'/1',name,path=str(attempt),force=False,quiet=True,unzip=False)
        path=attempt/name
        if not path.exists() and (attempt/(name+'.zip')).is_file():
            with zipfile.ZipFile(attempt/(name+'.zip')) as archive:
                members=archive.infolist()
                if len(members)!=1 or members[0].filename!=name or members[0].file_size!=ref['bytes']:
                    raise ValueError('Unexpected provider compression envelope')
                with archive.open(members[0]) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst)
        if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
            raise ValueError('Private native input readback differs; preserve partial')
    if metadata(api,REF)!=dict(private=True,version=1):raise ValueError('Native input version/privacy changed')
    result=dict(status='PRIVATE_NATIVE_VERSION1_INDEX_AND_BYTES_VERIFIED',dataset_ref=REF+'/1',
        files=expected,private=True,readback=attempt.relative_to(ROOT).as_posix(),GPU_calls=0,
        native_calls=0,model_calls=0,formal_execution_admitted=False)
    save(BASE/'READBACK.json',result)
    return result


if __name__=='__main__':
    if sys.argv[1:] not in (['create'],['reconcile']):raise SystemExit('Use create or reconcile only')
    from research.kaggle_adapter_20261024.account import authenticated_api
    try:
        result=(create if sys.argv[1]=='create' else reconcile)(authenticated_api())
        print(json.dumps(result,indent=2))
    except BaseException as error:
        print(json.dumps(dict(status='RECONCILE_REQUIRED_NO_REPLAY',error_type=type(error).__name__)))
        raise SystemExit(2)
