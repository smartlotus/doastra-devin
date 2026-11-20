"""Root-only single DownloadDataset -> Schannel comparison; no retries/mutations."""
import argparse
import contextlib
import hashlib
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
import zipfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'reports/kaggle_adapter_20261024/transport042'
PRIVATE=ROOT/'.runtime/kaggle_adapter_20261024/private/transport042'
CURL=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/curl.exe'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def quote(value):
    if any(ord(c)<32 or ord(c)==127 for c in value):raise ValueError('Unsafe config value')
    return '"'+value.replace('\\','\\\\').replace('"','\\"')+'"'


def curl_config(response, seconds, cap):
    request=response.request; url=request.url; u=urlsplit(url)
    if (response.status_code!=200 or request.method!='GET' or u.scheme!='https'
            or not u.hostname or u.username or u.password or u.fragment or u.port not in (None,443)):
        raise ValueError('Require final successful HTTPS GET')
    if url!=response.url:raise ValueError('Final request/response URL mismatch')
    if getattr(response,'headers',{}).get('Content-Encoding','identity').lower() not in ('','identity'):
        raise ValueError('Encoded HTTP body requires separate decoder parity review')
    # Credentials are copied only from the final SDK request to that exact host.
    # Curl has no redirect following, cookie jar, netrc, or external config.
    lines=['url = '+quote(url),'request = "GET"','proto = "=https"',
           'max-redirs = 0','connect-timeout = 15','max-time = '+str(seconds),
           'retry = 0','globoff','max-filesize = '+str(cap),'silent','fail',
           'write-out = "%{http_code}"']
    for key,value in request.headers.items():
        lower=key.lower()
        if not re.fullmatch(r'[A-Za-z0-9-]+',key):raise ValueError('Unsafe header name')
        if lower in ('host','proxy-authorization','proxy-connection','range','if-range'):
            raise ValueError('Unexpected request header')
        if lower in ('authorization','cookie','x-xsrf-token','x-csrf-token') and u.hostname not in ('api.kaggle.com','www.kaggle.com'):
            raise ValueError('Refuse credentials on non-Kaggle final host')
        if lower not in ('user-agent','accept','accept-encoding','connection','content-type',
                         'authorization','cookie','x-xsrf-token','x-csrf-token'):
            raise ValueError('Unrecognized final header')
        lines.append('header = '+quote(key+': '+value))
    return '\n'.join(lines)+'\n'


def verify_payload(raw, target, name, row, zipped):
    candidate=raw
    if zipped:
        with zipfile.ZipFile(raw) as z:
            if z.namelist()!=[name] or z.getinfo(name).file_size!=row['bytes']:
                raise ValueError('Unexpected ZIP')
            with z.open(name) as source,target.open('xb') as dest:shutil.copyfileobj(source,dest)
        candidate=target
    return dict(bytes=candidate.stat().st_size,sha256=sha(candidate),
                original_sha_verified=candidate.stat().st_size==row['bytes'] and sha(candidate)==row['sha256'])


def run_worker(pipe, spec):
    started=time.monotonic(); stage='sdk_response'; result={'status':'FAILED','stage':stage}
    try:
        import requests
        send=requests.sessions.Session.send
        def limited(session,request,**kwargs):
            kwargs['timeout']=(15,20);kwargs['verify']=True
            return send(session,request,**kwargs)
        requests.sessions.Session.send=limited
        from research.kaggle_adapter_20261024.account import authenticated_api
        from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
        owner,slug,version=spec['ref'].split('/')
        req=ApiDownloadDatasetRequest();req.owner_slug=owner;req.dataset_slug=slug
        req.dataset_version_number=int(version);req.file_name=spec['name']
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            api=authenticated_api()
            with api.build_kaggle_client() as client:
                response=client.datasets.dataset_api_client.download_dataset(req)
        try:
            remaining=int(spec['deadline']-5-time.monotonic())
            if remaining<=0:raise TimeoutError('No remaining transport time')
            cfg=curl_config(response,remaining,spec['row']['bytes']+1024*1024)
            basename=urlsplit(response.request.url).path.rsplit('/',1)[-1]
            if basename not in (spec['name'],spec['name']+'.zip'):
                raise ValueError('Unexpected download filename')
            zipped=basename==spec['name']+'.zip'
            result['sdk_http_status']=response.status_code
        finally:response.close()
        stage='curl_schannel';result['stage']=stage
        raw=Path(spec['private'])/'download.bin'
        # URL and headers exist only in stdin/in-memory. Never save stderr,
        # which can contain sensitive URLs, nor use verbose/header dumps.
        proc=subprocess.Popen([str(CURL),'-q','--config','-','--output',str(raw)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                              env={k:v for k,v in os.environ.items() if k not in ('KAGGLE_API_TOKEN','KAGGLE_KEY')})
        try: stdout,_=proc.communicate(cfg.encode('utf8'),timeout=remaining+1)
        except subprocess.TimeoutExpired:
            proc.kill();proc.communicate();raise TimeoutError('Curl deadline')
        result.update(curl_exit_code=proc.returncode,
                      http_status=int(stdout) if re.fullmatch(rb'\d{3}',stdout) else None,
                      transport_bytes=raw.stat().st_size if raw.exists() else 0)
        if raw.exists():result['transport_sha256']=sha(raw)
        if proc.returncode or result['http_status']!=200:
            result['error_type']='CURL_EXIT_'+str(proc.returncode)
        else:
            stage='verify_payload';result['stage']=stage
            result.update(verify_payload(raw,Path(spec['private'])/'payload.bin',spec['name'],spec['row'],zipped))
            result['status']='SHA_VERIFIED' if result['original_sha_verified'] else 'SHA_MISMATCH'
    except BaseException as exc:
        result.update(error_type=type(exc).__name__,stage=stage)
    result['elapsed_seconds']=round(time.monotonic()-started,3)
    pipe.send(result);pipe.close()


def main():
    deadline=time.monotonic()+115
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--staging',required=True);p.add_argument('--staging-sha256',required=True)
    p.add_argument('--file',required=True);p.add_argument('--attempt',required=True)
    a=p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',a.attempt):raise ValueError('Simple attempt name required')
    staging=Path(a.staging).resolve();staging.relative_to(ROOT)
    if sha(staging)!=a.staging_sha256:raise ValueError('Staging identity changed')
    value=json.loads(staging.read_text(encoding='utf8'));ref=value['dataset_ref'];row=value['files'][a.file]
    if (not re.fullmatch(r'lotus30/[a-z0-9-]+/[1-9][0-9]*',ref)
            or Path(a.file).name!=a.file or '/' in a.file or '\\' in a.file
            or not isinstance(row['bytes'],int) or not 0<row['bytes']<=512*1024**2
            or not re.fullmatch(r'[0-9a-f]{64}',row['sha256'])):raise ValueError('Exact frozen file required')
    version=subprocess.check_output([str(CURL),'--version'],timeout=5,text=True).splitlines()[0]
    if 'Schannel' not in version:raise ValueError('Schannel curl required')
    out=OUT/a.attempt;out.mkdir(parents=True,exist_ok=False)
    private=PRIVATE/a.attempt;private.mkdir(parents=True,exist_ok=False)
    # Set exact output directory private before provider/auth access.
    acl=subprocess.run(['icacls',str(private),'/inheritance:r','/grant:r',
                       os.environ['USERDOMAIN']+'\\'+os.environ['USERNAME']+':(OI)(CI)F',
                       '*S-1-5-18:(OI)(CI)F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
    if acl.returncode:raise RuntimeError('Private payload ACL failed')
    if shutil.disk_usage(private).free<3*1024**3+2*row['bytes']+1024*1024:
        raise OSError('Preserve 3GiB floor')
    if time.monotonic()>=deadline-5:raise TimeoutError('Setup consumed diagnostic budget')
    spec=dict(ref=ref,name=a.file,row=row,private=str(private),deadline=deadline)
    ctx=mp.get_context('spawn');receiver,sender=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=run_worker,args=(sender,spec));worker.start();sender.close()
    try:
        result=receiver.recv() if receiver.poll(max(0,deadline-time.monotonic())) else dict(status='FAILED',error_type='TOTAL_DEADLINE',stage='worker')
    finally:
        worker.join(0.1)
        if worker.is_alive():worker.terminate();worker.join(1)
        receiver.close()
    result.update(ref=ref,file=a.file,staging_sha256=a.staging_sha256,curl_version=version,
                  provider_mutations=0,automatic_retries=0,redirects_followed_by_curl=0,
                  private_payload_directory=str(private))
    with (out/'RESULT.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result));return 0 if result['status']=='SHA_VERIFIED' else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status='FAILED',error_type=type(exc).__name__)))
        raise SystemExit(1)
