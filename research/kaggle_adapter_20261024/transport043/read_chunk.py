"""Root-only one bounded Schannel Range chunk, or offline final verification."""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from research.kaggle_adapter_20261024.transport042 import diagnose as previous
sha=previous.sha
OUT=ROOT/'reports/kaggle_adapter_20261024/transport043'
PRIVATE=ROOT/'.runtime/kaggle_adapter_20261024/private/transport043'
FLOOR=3*1024**3


class ResumeRejected(ValueError):
    """Only fixed, nonsecret refusal reasons are allowed in public output."""


def write(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2)


def identity(response,name,row):
    # Same validated final GET/raw-vs-ZIP semantics as the installed SDK.
    previous.curl_config(response,1,row['bytes']+1024*1024)
    filename=urlsplit(response.request.url).path.rsplit('/',1)[-1]
    if filename not in (name,name+'.zip'):raise ValueError('Unknown representation')
    tag=response.headers.get('ETag','')
    if not re.fullmatch(r'"[\x21\x23-\x7e]+"',tag):
        raise ResumeRejected('STRONG_ETAG_REQUIRED')
    length=response.headers.get('Content-Length','')
    if not re.fullmatch(r'[1-9][0-9]*',length):raise ResumeRejected('KNOWN_TOTAL_LENGTH_REQUIRED')
    total=int(length);zipped=filename==name+'.zip'
    if total>row['bytes']+1024*1024 or (not zipped and total!=row['bytes']):
        raise ValueError('Representation size mismatch')
    return dict(etag=tag,total=total,zipped=zipped,filename=filename)


def parse_headers(path):
    if path.stat().st_size>65536:raise ValueError('Header dump exceeds bound')
    lines=path.read_bytes().decode('iso-8859-1').splitlines()
    status=None;headers={}
    for line in lines:
        if line.startswith('HTTP/'):
            match=re.fullmatch(r'HTTP/[^ ]+ ([0-9]{3})(?: .*)?',line)
            if not match:raise ValueError('Invalid response status')
            status=int(match[1]);headers={}
        elif ':' in line and status is not None:
            key,value=line.split(':',1);key=key.lower();value=value.strip()
            if key in ('etag','content-range','content-length','content-encoding'):
                if key in headers:raise ValueError('Ambiguous response header')
                headers[key]=value
    return status,headers


def accept_chunk(path,header_path,code,start,end,entity):
    status,h=parse_headers(header_path)
    if status!=206:raise ResumeRejected('EXACT_206_REQUIRED_NO_200_APPEND')
    if h.get('etag')!=entity['etag']:raise ResumeRejected('ENTITY_CHANGED')
    if h.get('content-range')!=f"bytes {start}-{end}/{entity['total']}":
        raise ResumeRejected('CONTENT_RANGE_DIFFERS')
    if h.get('content-encoding','identity').lower() not in ('','identity'):
        raise ValueError('Encoded Range body refused')
    expected=end-start+1
    if h.get('content-length')!=str(expected):raise ValueError('Range length differs')
    size=path.stat().st_size if path.is_file() else 0
    # Only a complete transfer or an authenticated prefix truncated by timeout /
    # orderly early EOF is reusable. Other transport failures remain unaccepted.
    if code not in (0,18,28) or not 0<size<=expected or (code==0 and size!=expected):
        raise ValueError('No accepted range prefix')
    return dict(path=str(path.resolve()),start=start,bytes=size,sha256=sha(path))


def validate_state(state,spec,private_root=PRIVATE):
    for key in ('ref','name','row','staging_sha256'):
        if state.get(key)!=spec[key]:raise ValueError('Prior exact file identity differs')
    entity=state['entity'];offset=0
    if not re.fullmatch(r'"[\x21\x23-\x7e]+"',entity['etag']):raise ValueError('Strong prior ETag required')
    for chunk in state['chunks']:
        path=Path(chunk['path']).resolve();path.relative_to(private_root.resolve())
        if (path.is_symlink() or chunk['start']!=offset or chunk['bytes']<=0
                or not path.is_file() or path.stat().st_size!=chunk['bytes'] or sha(path)!=chunk['sha256']):
            raise ValueError('Prior contiguous bytes/SHA differ')
        offset+=chunk['bytes']
    if offset>entity['total']:raise ValueError('Prior bytes exceed total')
    return offset


def curl_transfer(config,raw,headers,seconds,curl=previous.CURL):
    # Caller supplies policy-checked config. Tests use only a loopback fixture.
    proc=subprocess.Popen([str(curl),'-q','--config','-','--output',str(raw),'--dump-header',str(headers)],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        env={k:v for k,v in os.environ.items() if k not in ('KAGGLE_API_TOKEN','KAGGLE_KEY')})
    try:proc.communicate(config.encode('utf8'),timeout=seconds+1)
    except subprocess.TimeoutExpired:
        proc.kill();proc.communicate();return 28
    return proc.returncode


def complete(state,spec,destination,private_root=PRIVATE):
    if validate_state(state,spec,private_root)!=state['entity']['total']:raise ValueError('Representation incomplete')
    raw=destination/'assembled.bin'
    with raw.open('xb') as out:
        for chunk in state['chunks']:
            with Path(chunk['path']).open('rb') as source:shutil.copyfileobj(source,out)
    return previous.verify_payload(raw,destination/'payload.bin',spec['name'],spec['row'],state['entity']['zipped'])


def worker(pipe,spec):
    stage='validate_prior';result=dict(status='FAILED',stage=stage)
    try:
        destination=Path(spec['private']);state=None;offset=0
        if spec['prior']:
            state=json.loads(Path(spec['prior']).read_text(encoding='utf8'))
            offset=validate_state(state,spec)
        if spec['finalize']:
            stage='full_sha_verify'
            if state is None:raise ValueError('Exact prior state required')
            result.update(complete(state,spec,destination))
            result['status']='SHA_VERIFIED' if result['original_sha_verified'] else 'SHA_MISMATCH'
        else:
            if state and offset==state['entity']['total']:raise ValueError('Use offline finalize; no more downloads')
            stage='sdk_response'
            import requests
            original=requests.sessions.Session.send
            def limited(session,request,**kwargs):
                kwargs['timeout']=(15,20);kwargs['verify']=True
                return original(session,request,**kwargs)
            requests.sessions.Session.send=limited
            from research.kaggle_adapter_20261024.account import authenticated_api
            from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
            owner,slug,version=spec['ref'].split('/')
            req=ApiDownloadDatasetRequest();req.owner_slug=owner;req.dataset_slug=slug
            req.dataset_version_number=int(version);req.file_name=spec['name']
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                api=authenticated_api()
                with api.build_kaggle_client() as client:response=client.datasets.dataset_api_client.download_dataset(req)
            try:
                entity=identity(response,spec['name'],spec['row'])
                if state and entity!=state['entity']:raise ResumeRejected('REMOTE_ENTITY_OR_REPRESENTATION_CHANGED')
                end=min(entity['total']-1,offset+spec['chunk_bytes']-1)
                remaining=int(spec['deadline']-5-time.monotonic())
                if remaining<=0:raise TimeoutError('No transport time remains')
                config=previous.curl_config(response,remaining,end-offset+1)
                config+='header = '+previous.quote(f'Range: bytes={offset}-{end}')+'\n'
                config+='header = '+previous.quote('If-Range: '+entity['etag'])+'\n'
            finally:response.close()
            stage='curl_range';raw=destination/'chunk.bin';headers=destination/'response.headers'
            code=curl_transfer(config,raw,headers,remaining)
            result.update(curl_exit_code=code,downloaded_bytes=raw.stat().st_size if raw.exists() else 0)
            stage='validate_range'
            chunk=accept_chunk(raw,headers,code,offset,end,entity)
            if state is None:
                state={key:spec[key] for key in ('ref','name','row','staging_sha256')}
                state.update(entity=entity,chunks=[])
            state['chunks'].append(chunk)
            write(destination/'ACCEPTED.json',state)
            total=offset+chunk['bytes']
            result.update(status='READY_TO_VERIFY' if total==entity['total'] else 'PARTIAL_VERIFIED_FOR_RESUME',
                http_status=206,accepted_chunk_bytes=chunk['bytes'],accepted_chunk_sha256=chunk['sha256'],
                total_accepted_bytes=total,representation_bytes=entity['total'],remaining_bytes=entity['total']-total,
                representation='ZIP' if entity['zipped'] else 'RAW',
                accepted_state=str(destination/'ACCEPTED.json'))
        result['stage']=stage
    except BaseException as exc:
        result.update(error_type=type(exc).__name__,stage=stage)
        if isinstance(exc,ResumeRejected):result['reason']=str(exc)
    pipe.send(result);pipe.close()


def main():
    started=time.monotonic();deadline=started+115
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('staging','staging-sha256','file','attempt'):p.add_argument('--'+name,required=True)
    p.add_argument('--prior',help='Exact private ACCEPTED.json emitted by043, never042 raw prefix')
    p.add_argument('--chunk-bytes',type=int,default=4*1024**2)
    p.add_argument('--finalize',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',a.attempt) or not 65536<=a.chunk_bytes<=4*1024**2:
        raise ValueError('Simple attempt name and64KiB..4MiB chunk required')
    staging=Path(a.staging).resolve();staging.relative_to(ROOT)
    if sha(staging)!=a.staging_sha256:raise ValueError('Frozen staging changed')
    value=json.loads(staging.read_text(encoding='utf8'));ref=value['dataset_ref'];row=value['files'][a.file]
    if (not re.fullmatch(r'lotus30/[a-z0-9-]+/[1-9][0-9]*',ref) or Path(a.file).name!=a.file
            or '/' in a.file or '\\' in a.file or not 0<row['bytes']<=512*1024**2
            or not re.fullmatch(r'[0-9a-f]{64}',row['sha256'])):raise ValueError('Exact frozen file required')
    prior=None
    if a.prior:
        prior=Path(a.prior).resolve();prior.relative_to(PRIVATE.resolve())
        if prior.name!='ACCEPTED.json':raise ValueError('Exact accepted043 state required')
    version=subprocess.check_output([str(previous.CURL),'--version'],timeout=5,text=True).splitlines()[0]
    if 'Schannel' not in version:raise ValueError('Schannel required')
    output=OUT/a.attempt;output.mkdir(parents=True,exist_ok=False)
    private=PRIVATE/a.attempt;private.mkdir(parents=True,exist_ok=False)
    acl=subprocess.run(['icacls',str(private),'/inheritance:r','/grant:r',
        os.environ['USERDOMAIN']+'\\'+os.environ['USERNAME']+':(OI)(CI)F','*S-1-5-18:(OI)(CI)F'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
    if acl.returncode:raise RuntimeError('Private ACL failure')
    reserve=2*row['bytes']+2*1024**2 if a.finalize else a.chunk_bytes
    if shutil.disk_usage(private).free<FLOOR+reserve:raise OSError('3GiB floor required')
    if time.monotonic()>deadline-5:raise TimeoutError('Setup budget exhausted')
    spec=dict(ref=ref,name=a.file,row=row,staging_sha256=a.staging_sha256,private=str(private),
              prior=str(prior) if prior else None,finalize=a.finalize,chunk_bytes=a.chunk_bytes,deadline=deadline)
    ctx=mp.get_context('spawn');receiver,sender=ctx.Pipe(duplex=False)
    process=ctx.Process(target=worker,args=(sender,spec));process.start();sender.close()
    try:
        result=receiver.recv() if receiver.poll(max(0,deadline-time.monotonic())) else dict(status='FAILED',error_type='TOTAL_DEADLINE')
    finally:
        process.join(.1)
        if process.is_alive():process.terminate();process.join(1)
        receiver.close()
    result.update(ref=ref,file=a.file,staging_sha256=a.staging_sha256,curl_version=version,
        elapsed_seconds=round(time.monotonic()-started,3),operation_budget_seconds=120,
        provider_mutations=0,automatic_retries=0,scientific_budget_changed=False,
        private_payload_directory=str(private))
    write(output/'RESULT.json',result);print(json.dumps(result))
    return 0 if result['status'] in ('PARTIAL_VERIFIED_FOR_RESUME','READY_TO_VERIFY','SHA_VERIFIED') else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status='FAILED',error_type=type(exc).__name__)))
        raise SystemExit(1)
