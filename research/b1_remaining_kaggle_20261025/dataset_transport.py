"""One private immutable dataset upload and exact-version byte readback.

Standard-library-only imports allow the existing Kaggle SDK interpreter.
Upload intent/error never triggers another create, update or GPU allocation.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile
import uuid

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest


def validate(packet):
    packet=Path(packet);value=read(packet/'PACKET.json')
    if (value['schema']!='b1.predecessor-input.v1'
            or value['role'] not in ('ACCEPTED_B1_PREDECESSOR','TRANSPORT_FIXTURE_ONLY','QUALIFIED_REFERENCE_ONLY')
            or value['private'] is not True or value['version']!=1
            or value['automatic_replay'] is not False or value['model_input_admitted'] is not False
            or not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]{5,49}',value['dataset_ref'])
            or digest({k:v for k,v in value.items() if k not in ('packet_id','dataset_ref')})!=value['packet_id']):
        raise ValueError('Immutable private packet identity differs')
    descriptor = 'B1_REFERENCE.json' if value['role']=='QUALIFIED_REFERENCE_ONLY' else 'B1_PREDECESSOR_ACCEPTANCE.json'
    if set(value['files'])!={descriptor,'state.pt'}:
        raise ValueError('Exact receipt and capsule pair required')
    if set(p.name for p in packet.iterdir())!=set(value['files'])|{'PACKET.json','dataset-metadata.json'}:
        raise ValueError('Unexpected packet content; no upload')
    for name,expected in value['files'].items():
        path=packet/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=expected['bytes'] or sha(path)!=expected['sha256']:
            raise ValueError('Packet bytes differ: '+name)
    metadata=read(packet/'dataset-metadata.json')
    if metadata['id']!=value['dataset_ref'] or metadata['licenses']!=[dict(name='CC0-1.0')]:
        raise ValueError('Private dataset metadata differs')
    return value


def create_once(packet,operation,api):
    packet,operation=Path(packet),Path(operation);value=validate(packet)
    if operation.exists():raise FileExistsError('Existing dataset attempt; reconcile only, no repeat create')
    operation.mkdir(parents=True,exist_ok=False)
    atomic(operation/'INTENT.json',dict(packet_id=value['packet_id'],packet_sha256=sha(packet/'PACKET.json'),
        dataset_ref=value['dataset_ref'],private=True,version=1,automatic_replay=False))
    old_temp=tempfile.tempdir;private_temp=operation/'temporary';private_temp.mkdir()
    tempfile.tempdir=str(private_temp.resolve())
    original_retry=api.with_retry
    def retry_policy(func,*args,**kwargs):
        if getattr(func,'__name__',None)=='create_dataset':
            return original_retry(func,max_retries=1)
        return original_retry(func,*args,**kwargs)
    api.with_retry=retry_policy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            raw=api.dataset_create_new(str(packet.resolve()),public=False,quiet=True,convert_to_csv=False,dir_mode='skip').to_dict()
        atomic(operation/'CREATE_RESPONSE.json',raw)
        if raw.get('error') or str(raw.get('status','')).lower() in ('error','failed'):
            return dict(status='CREATE_REJECTED_RECONCILE_NO_RETRY',dataset_ref=value['dataset_ref'])
        return dict(status='CREATE_RETURNED_INDEX_AND_BYTES_UNVERIFIED',dataset_ref=value['dataset_ref'])
    except BaseException as error:
        atomic(operation/'CREATE_ERROR.json',dict(status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(error).__name__))
        raise
    finally:
        tempfile.tempdir=old_temp;api.with_retry=original_retry


def metadata(api,ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    request=ApiGetDatasetRequest();request.owner_slug='lotus30';request.dataset_slug=ref.split('/')[1]
    with api.build_kaggle_client() as client:
        value=client.datasets.dataset_api_client.get_dataset(request)
    return dict(private=value.is_private,version=value.current_version_number)


def indexed_files(api,ref):
    files={};token=None;seen=set()
    for unused in range(5):
        response=api.dataset_list_files(ref,page_token=token,page_size=100)
        if response.error_message:raise ValueError('Provider dataset index error')
        for row in response.dataset_files:
            if row.name in files:raise ValueError('Duplicate indexed member')
            files[row.name]=row.total_bytes
        token=response.next_page_token
        if not token:return files
        if token in seen:raise ValueError('Repeated index cursor')
        seen.add(token)
    raise ValueError('Packet index exceeds bounded scope')


def reconcile(packet,operation,api,*,describe=metadata):
    packet,operation=Path(packet),Path(operation);value=validate(packet);intent=read(operation/'INTENT.json')
    if (intent['packet_id']!=value['packet_id'] or intent['packet_sha256']!=sha(packet/'PACKET.json')
            or intent['dataset_ref']!=value['dataset_ref']):raise ValueError('Upload intent differs')
    if describe(api,value['dataset_ref'])!=dict(private=True,version=1):
        raise ValueError('Private exact dataset version1 required; never follow latest')
    ref=value['dataset_ref']+'/1'
    expected=dict(value['files'],**{'PACKET.json':dict(bytes=(packet/'PACKET.json').stat().st_size,sha256=sha(packet/'PACKET.json'))})
    actual=indexed_files(api,ref)
    if actual!={k:v['bytes'] for k,v in expected.items()}:
        return dict(status='INDEX_PENDING_NO_GPU',dataset_ref=ref,indexed_files=len(actual))
    readback=operation/'readback';readback.mkdir(exist_ok=True)
    for name,item in expected.items():
        path=readback/name
        if not path.exists():
            attempt=readback/('download-'+uuid.uuid4().hex);attempt.mkdir()
            candidate=attempt/name
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(ref,name,path=str(attempt.resolve()),force=False,quiet=True,unzip=False)
            zipped=attempt/(name+'.zip')
            if not candidate.exists() and zipped.is_file():
                with zipfile.ZipFile(zipped) as archive:
                    members=archive.infolist()
                    if len(members)!=1 or members[0].filename!=name or members[0].file_size!=item['bytes']:
                        raise ValueError('Unexpected download compression envelope')
                    with archive.open(members[0]) as src,candidate.open('xb') as dst:shutil.copyfileobj(src,dst)
            if candidate.stat().st_size!=item['bytes'] or sha(candidate)!=item['sha256']:
                raise ValueError('Provider download bytes differ; partial attempt retained')
            os.link(candidate,path)
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Provider readback bytes differ; retain partial, no overwrite')
    if describe(api,value['dataset_ref'])!=dict(private=True,version=1):raise ValueError('Dataset changed during readback')
    result=dict(status='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED',dataset_ref=ref,packet_id=value['packet_id'],
        packet_sha256=sha(packet/'PACKET.json'),role=value['role'],files=expected,
        private=True,model_input_admitted=False,gpu_calls=0)
    path=operation/'READBACK.json'
    if path.exists():
        if read(path)!=result:raise ValueError('Existing readback receipt conflicts')
    else:atomic(path,result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['create','reconcile'])
    parser.add_argument('--packet',required=True);parser.add_argument('--operation',required=True)
    args=parser.parse_args()
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    try:
        result=create_once(args.packet,args.operation,api) if args.action=='create' else reconcile(args.packet,args.operation,api)
        print(json.dumps(result))
    except Exception as error:
        print(json.dumps({'status':'RECONCILE_REQUIRED_NO_REPLAY','error_type':type(error).__name__}))
        raise SystemExit(1)


if __name__=='__main__':main()
