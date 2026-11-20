"""Read-only streaming tar.gz member hashes; never stores or loads checkpoints."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import tarfile
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'
FILE_ID='1Sf0vO-hs2W0KVfN4Lf-BAKDAPu0gxwx4'
EXPECTED_BYTES=257418647
EXPECTED_SHA='d8c0d352d2e8e034ba2a88fed8973a6501c6cd3199728de5c3ca84515f985360'


def sensitive(value):
    if isinstance(value,dict):
        if any(k.lower() in {'access_token','refresh_token','client_secret','runtime_proxy_token','authorization'} for k in value):return True
        return any(sensitive(x) for x in value.values())
    if isinstance(value,list):return any(sensitive(x) for x in value)
    return False


def main():
    private=REPORT/'.private/b1_sdk005_archive_scan'
    output=REPORT/'B1_SDK005_ARCHIVE_INDEX_062.json'
    small=REPORT/'b1_sdk005_archive_small_json'
    if not private.is_dir() or output.exists() or small.exists():raise ValueError('New verified private scan directory and immutable output required')
    source=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!='77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa':raise ValueError('Frozen read API source differs')
    spec=importlib.util.spec_from_file_location('b1_archive_read',source);tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    class Cached:
        def bearer(self,force=False):
            if force:raise RuntimeError('Read-only scanner never refreshes credentials')
            value=json.loads((ROOT/'.runtime/drive_transport_20261021/private/token.json').read_bytes())
            expiry=datetime.fromisoformat(value['expiry'].replace('Z','+00:00')).timestamp()
            if expiry<=time.time()+60 or set(value['scopes'])!=set(tr.SCOPES):raise RuntimeError('Existing cached Drive grant insufficient')
            return value['token'],None
    import requests
    proxy=requests.utils.get_environ_proxies('https://www.googleapis.com/').get('https')
    if not proxy:raise RuntimeError('Existing user route absent')
    session=requests.Session();session.trust_env=False;session.proxies={'http':proxy,'https':proxy}
    session.verify=os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
    api=tr.DriveAPI(Cached(),session=session);response=None
    result=dict(schema='doastra.storage.stream_archive_index.v1',observed_at_utc=datetime.now(timezone.utc).isoformat(),
        archive=dict(file_id=FILE_ID,expected_bytes=EXPECTED_BYTES,expected_sha256=EXPECTED_SHA),
        members=[],regular_bytes_hashed=0,small_JSONs_saved=[],model_or_torch_loads=0,
        checkpoints_saved_to_disk=0,credential_refreshes=0,provider_writes=0,VM_calls=0)
    staged=private/'small_pending';staged.mkdir();pending=[];parsed_json={}
    class Reader:
        def __init__(self,raw):self.raw=raw;self.count=0;self.digest=hashlib.sha256()
        def read(self,n=-1):
            b=self.raw.read(n)
            self.count+=len(b)
            if self.count>EXPECTED_BYTES:raise ValueError('Archive stream exceeded exact frozen length')
            self.digest.update(b);return b
    try:
        meta=api.metadata(FILE_ID)
        if int(meta.get('size',-1))!=EXPECTED_BYTES:raise ValueError('Original provider archive length differs')
        response=api.request('GET',tr.API+'files/'+FILE_ID,params={'alt':'media'},
            headers={'Accept-Encoding':'identity','Cache-Control':'no-cache'},stream=True)
        if response.headers.get('Content-Encoding','identity') not in ('','identity'):
            raise ValueError('Unexpected transfer encoding prevents stored-byte hash')
        reader=Reader(response.raw);seen=set()
        with tarfile.open(fileobj=reader,mode='r|gz') as archive:
            for member in archive:
                name=member.name
                if name in seen:raise ValueError('Duplicate archive member path; no preferred occurrence')
                seen.add(name);row=dict(path=name,size=member.size,kind='regular' if member.isfile() else 'directory' if member.isdir() else 'other',sha256=None)
                if member.isfile():
                    checksum=hashlib.sha256();count=0;capture=bytearray() if name.endswith('.json') and member.size<=1024*1024 else None
                    stream=archive.extractfile(member)
                    while True:
                        block=stream.read(1024*1024)
                        if not block:break
                        count+=len(block);checksum.update(block)
                        if capture is not None:capture.extend(block)
                    stream.close()
                    if count!=member.size:raise ValueError('Truncated member')
                    row['sha256']=checksum.hexdigest();result['regular_bytes_hashed']+=count
                    if capture is not None:
                        path=PurePosixPath(name);safe=not path.is_absolute() and '..' not in path.parts and not any(s in path.parts for s in ('.private','credentials','secrets'))
                        try:value=json.loads(capture)
                        except ValueError:value=None
                        if safe and value is not None and not sensitive(value):
                            normalized=Path(*[x for x in path.parts if x not in ('','. ')])
                            target=staged/normalized;target.resolve().relative_to(staged.resolve());target.parent.mkdir(parents=True,exist_ok=True)
                            with target.open('xb') as f:f.write(capture);f.flush();os.fsync(f.fileno())
                            pending.append((name,target,normalized));parsed_json[name]=value
                        else:row['small_json_not_saved']='Unsafe path, invalid JSON or credential fields'
                result['members'].append(row)
        # tar EOF may precede gzip padding/trailer; hash every remaining stored byte.
        while reader.read(1024*1024):pass
        if reader.count!=EXPECTED_BYTES or reader.digest.hexdigest()!=EXPECTED_SHA:raise ValueError('Whole original archive byte SHA/length mismatch')
        small.mkdir()
        for name,path,relative in pending:
            target=small/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
            result['small_JSONs_saved'].append(dict(member_path=name,path=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        hashes={}
        for row in result['members']:
            if row['sha256']:hashes.setdefault(row['sha256'],[]).append(row['path'])
        refs=[]
        def walk(value,pointer,file):
            if isinstance(value,dict):
                for k,v in value.items():walk(v,pointer+'/'+str(k),file)
            elif isinstance(value,list):
                for i,v in enumerate(value):walk(v,pointer+'/'+str(i),file)
            elif isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value):
                refs.append(dict(JSON_member=file,pointer=pointer,sha256=value,matching_archive_members=hashes.get(value,[])))
        for name,value in parsed_json.items():walk(value,'',name)
        result.update(status='WHOLE_ARCHIVE_AND_ALL_REGULAR_MEMBER_SHA256_VERIFIED',
            actual_archive_bytes=reader.count,actual_archive_sha256=reader.digest.hexdigest(),
            JSON_sha256_references=refs,checkpoint_members=[x for x in result['members'] if x['path'].endswith(('.pt','.pth','.safetensors'))],
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            not_claimed='Checkpoint contents were not deserialized or interpreted as learned behavior')
    except Exception as error:
        raw=traceback.format_exc().encode()
        with (private/'scan_error.txt').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        result.update(status='ARCHIVE_SCAN_NOT_FULLY_VERIFIED',error_type=type(error).__name__,private_error_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        if response is not None:response.close()
        session.close()
    with output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps({k:v for k,v in result.items() if k not in ('members','JSON_sha256_references','small_JSONs_saved','checkpoint_members')}))
    return 0 if result['status']=='WHOLE_ARCHIVE_AND_ALL_REGULAR_MEMBER_SHA256_VERIFIED' else 1


if __name__=='__main__':raise SystemExit(main())
