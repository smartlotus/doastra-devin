"""Venv-side resumable output download for one segment kernel.

Lists the kernel session output (bounded pages) and downloads each expected
file with HTTP Range resume and retries, laying files out with the unit
prefix stripped so collect_local can audit them. Writes DOWNLOAD_INDEX.json
with byte sizes and hashes.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import subprocess


def download_curl(url, target):
    """Use Windows TLS transport; keep signed URLs off the process command line."""
    if not url.startswith('https://') or any(c in url for c in ('\r','\n','"','\\')):
        raise ValueError('Expected HTTPS provider download URL')
    target=Path(target)
    command=['curl.exe','--config','-','--silent','--show-error','--fail','--location',
             '--http1.1','--tls-max','1.2',
             '--proto','=https','--proto-redir','=https','--connect-timeout','15',
             '--max-time','300','--max-filesize','2147483648','--continue-at','-',
             '--output',str(target)]
    try:
        result=subprocess.run(command,input=('url = "'+url+'"\n').encode(),capture_output=True,timeout=310)
        if result.returncode == 0:
            return
    except subprocess.TimeoutExpired:
        pass
    # One bounded fallback, retaining the exact partial prefix. No new save.
    import requests
    with requests.Session() as session:
        download_resumable(session, url, target, attempts=1)

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, sha


def fetch_retry(action, attempts=8, delay=15.0):
    for attempt in range(attempts):
        try:
            return action()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(min(delay * (1.5 ** attempt), 180.0))


def list_outputs(api, ref):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    listed = {}
    token = ''
    with api.build_kaggle_client() as client:
        service = client.kernels.kernels_api_client
        for page in range(12):
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug = ref.split('/')
            request.page_token = token
            response = fetch_retry(lambda: service.list_kernel_session_output(request).to_dict())
            for row in response.get('files') or []:
                listed[row['fileName']] = row['url']
            token = response.get('nextPageToken') or ''
            if not token:
                return listed
    raise RuntimeError('output listing exceeds bounded pages')


def download_resumable(session, url, target, attempts=3, *, _force_full=False):
    """Validate ranges before append; original archive audit remains mandatory.

    Interrupted bytes are retained. The parent bounds total collection time.
    A completed transport alone does not permit controller advancement.
    """
    target=Path(target)
    for attempt in range(attempts):
        have = target.stat().st_size if target.exists() else 0
        headers = {'Accept-Encoding':'identity'}
        if have and not _force_full:headers['Range']=f'bytes={have}-'
        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if response.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError('Encoded response cannot be used for byte-range resume')
                if response.status_code==416:
                    match=re.fullmatch(r'bytes \*/(\d+)',response.headers.get('Content-Range',''))
                    if not _force_full and have and match and int(match[1])==have:return
                    if not _force_full and have and not response.headers.get('Content-Range'):
                        response.close()
                        return download_resumable(session,url,target,attempts=1,_force_full=True)
                    raise ValueError('Unsatisfied range does not confirm retained length')
                if response.status_code == 206:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match:raise ValueError('Missing byte-range identity')
                    start,end,total=map(int,match.groups())
                    if _force_full or start!=have or not start<=end<total:
                        raise ValueError('Response range differs from retained bytes')
                    expected=end-start+1;mode='ab'
                elif response.status_code == 200:
                    length=response.headers.get('Content-Length','')
                    if not length.isdecimal():raise ValueError('Full output length required')
                    total=expected=int(length);mode='wb'
                else:
                    raise RuntimeError(f'output fetch {response.status_code}')
                length=response.headers.get('Content-Length')
                if length is not None and (not length.isdecimal() or int(length)!=expected):
                    raise ValueError('Conflicting response length')
                received=0
                with target.open(mode) as output:
                    for chunk in response.iter_content(1 << 20):
                        if received+len(chunk)>expected:
                            raise ValueError('Response exceeds declared byte range')
                        output.write(chunk)
                        received+=len(chunk)
                if received!=expected or target.stat().st_size!=total:
                    raise ValueError('Incomplete output retained for exact-range continuation')
            return
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(min(8.0 * (attempt + 1), 90.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', required=True)
    parser.add_argument('--expected', required=True,
                        help='JSON list of output-relative file names')
    parser.add_argument('--destination', required=True)
    parser.add_argument('--transport',choices=('requests','curl'),default='requests')
    args = parser.parse_args()
    import requests
    destination = Path(args.destination)
    payload = destination / 'files'
    payload.mkdir(parents=True, exist_ok=True)
    from research.kaggle_adapter_20261024.account import authenticated_api
    listed = fetch_retry(lambda: list_outputs(authenticated_api(), args.ref))
    expected = json.loads(Path(args.expected).read_text(encoding='utf-8'))
    resolved = {}
    for name in expected:
        matches = [key for key in listed if key == name or key.endswith('/' + name)]
        if len(matches) != 1:
            raise RuntimeError(f'expected output missing or ambiguous: {name} -> {matches[:3]}')
        resolved[name] = listed[matches[0]]
    session = requests.Session()
    session.headers.update({'User-Agent': 'kaggle-tooling'})
    records = {}
    for name in sorted(resolved):
        target = payload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.transport=='curl':download_curl(resolved[name],target)
        else:download_resumable(session, resolved[name], target)
        records[name] = dict(bytes=target.stat().st_size, sha256=sha(target))
    atomic(destination / 'DOWNLOAD_INDEX.json', dict(ref=args.ref, files=records,
        observed_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps({'downloaded': len(records)}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # HTTP exceptions may contain signed URLs; retain only the safe type.
        print(json.dumps({'error_type':type(error).__name__,'partial_retained':True}))
        raise SystemExit(1)
