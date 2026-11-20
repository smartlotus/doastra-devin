"""Bounded ranged transfer of two committed mainline negative-example archives.

Uses the same own runtime proxy credentials as the official CLI. The documented
authenticated Jupyter /files handler supports byte ranges, avoiding large base64
Contents API responses. Never executes code or changes any remote file.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
from urllib.parse import quote
import requests

ROOT=Path(__file__).resolve().parents[2]
ALLOWED={
    'hold_fail':dict(receipt='HOLD_FAIL_SOURCE_RECEIPT.json',output='hold_fail_root.tar'),
    'censored':dict(receipt='RESOURCE_CENSORED_SOURCE_RECEIPT.json',output='censored_root.tar'),
}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('fixture',choices=ALLOWED);a=p.parse_args()
    spec=ALLOWED[a.fixture];report=ROOT/'reports/pusht_round2_20261020_v1'
    receipt=json.loads((report/spec['receipt']).read_text(encoding='utf8'))
    sessions=json.loads((ROOT/'.runtime/colab_cli_20261020/private/sessions.json').read_text(encoding='utf8'))
    own=sessions['pusht-mainline-collect-cpu-20261020']
    if own['endpoint']!='m-s-kkb-euw4b1-4dykhbnde8j9':raise RuntimeError('Own collection endpoint changed; inspect ownership')
    remote='/content/drive/MyDrive/doastra_round2/mainline_pusht/cohort_a9136da136ec8dea/collection/'+receipt['archive']
    if receipt['bytes']>160*1024**2:raise ValueError('Negative fixture transfer scope exceeds160MiB')
    output=ROOT/'.runtime/pusht_round2_20261020_v1'/spec['output']
    partial=output.with_suffix('.tar.partial');journal=output.with_suffix('.tar.TRANSFER.json')
    if output.exists() or partial.exists() or journal.exists():raise FileExistsError('Existing transfer must be inspected; no automatic replay')
    begun=time.monotonic();received=0;blocks=[];limit=300;chunk=8*1024**2
    session=requests.Session()
    url=own['url'].rstrip('/')+'/files/'+quote(remote.strip('/'),safe='/')
    try:
        with partial.open('xb') as target:
            while received<receipt['bytes']:
                if time.monotonic()-begun>=limit:raise TimeoutError('Bounded300s read-only transfer limit')
                end=min(receipt['bytes']-1,received+chunk-1)
                with session.get(url,params={'authuser':'0','colab-runtime-proxy-token':own['token']},
                     headers={'Range':f'bytes={received}-{end}'},stream=True,
                     timeout=(10,45),allow_redirects=False) as response:
                    expected=f'bytes {received}-{end}/{receipt["bytes"]}'
                    if response.status_code!=206 or response.headers.get('Content-Range')!=expected:
                        raise RuntimeError('Server did not confirm the exact immutable byte range')
                    start=received;block_hash=hashlib.sha256()
                    for data in response.iter_content(1024**2):
                        if time.monotonic()-begun>=limit:raise TimeoutError('Transfer wall limit')
                        if data:
                            received+=len(data)
                            if received>end+1:raise RuntimeError('Unexpected range overflow')
                            target.write(data);block_hash.update(data)
                    if received!=end+1:raise RuntimeError('Incomplete byte range; retained partial is not committed')
                    target.flush();os.fsync(target.fileno())
                    blocks.append(dict(start=start,end=end,sha256=block_hash.hexdigest()))
                    journal.write_text(json.dumps(dict(status='TRANSFERRING',remote_archive=receipt['archive'],
                        expected_sha256=receipt['sha256'],received=received,blocks=blocks),indent=2),encoding='utf8')
        if partial.stat().st_size!=receipt['bytes'] or sha(partial)!=receipt['sha256']:
            raise ValueError('Downloaded negative archive differs from its source commit')
        partial.rename(output)
        result=dict(status='VERIFIED_RANGE_DOWNLOAD_OWN_MAINLINE_RAW_FIXTURE',fixture=a.fixture,
            bytes=receipt['bytes'],sha256=receipt['sha256'],elapsed_s=time.monotonic()-begun,
            ranges=len(blocks),remote_code_executed=False,remote_file_modified=False,
            purpose='State-specific negative-data audit qualification only; not model/optimizer download')
        with (report/('NEGATIVE_FIXTURE_TRANSFER_'+a.fixture+'.json')).open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps(result,indent=2))
    finally:session.close()


if __name__=='__main__':
    try:main()
    except requests.RequestException as exc:
        # requests' default traceback includes the authenticated URL query.
        # Keep errors useful without exposing runtime proxy credentials.
        raise SystemExit('Read-only fixture transfer failed: '+type(exc).__name__+
                         '; partial evidence retained, no remote computation or automatic retry.') from None
