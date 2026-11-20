"""Collect the completed CPU probe through bounded native TLS, without resubmission."""
import json
import subprocess
from urllib.parse import urlsplit

from . import provider_cpu_probe as p
from research.b1_remaining_kaggle_20261025.windows_read_transport import quote

OP = p.BASE / 'output_recovery002'
RPC = '/v1/kernels.KernelsApiService/ListKernelSessionOutput'
LIMIT = 1048576


def native_list(prepared, **kwargs):
    from requests import Response
    url = urlsplit(prepared.url)
    if (prepared.method != 'POST' or url.scheme != 'https' or url.netloc != 'api.kaggle.com'
            or url.path != RPC or url.query or url.fragment):
        raise ValueError('Only exact output-list read RPC allowed')
    body = prepared.body or '{}'
    if isinstance(body, bytes):
        body = body.decode('utf8')
    data = json.loads(body)
    if data.get('userName') != 'lotus30' or data.get('kernelSlug') != p.REF.split('/')[1]:
        raise ValueError('Only original CPU probe output allowed')
    config = ['url = ' + quote(prepared.url), 'request = "POST"', 'data = ' + quote(body)]
    for key, value in prepared.headers.items():
        if key.lower() not in ('content-length', 'connection', 'accept-encoding'):
            config.append('header = ' + quote(key + ': ' + value))
    config += ['header = "Accept-Encoding: identity"', 'header = "Connection: close"']
    result = subprocess.run(['curl.exe', '--config', '-', '--silent', '--show-error',
        '--proto', '=https', '--http1.1', '--tls-max', '1.2',
        '--connect-timeout', '15', '--max-time', '30',
        '--max-filesize', str(LIMIT), '--write-out', '\n%{http_code}'],
        input=('\n'.join(config) + '\n').encode(), capture_output=True, timeout=35)
    if result.returncode or len(result.stdout) > LIMIT:
        raise RuntimeError('Bounded native output-list read failed')
    payload, code = result.stdout.rsplit(b'\n', 1)
    response = Response()
    response.status_code = int(code)
    response._content = payload
    response.encoding = 'utf8'
    response.url = prepared.url
    response.request = prepared
    return response


def validate_receipt(value):
    if any(value.get(k) != 0 for k in
           ('model_calls', 'native_simulation_calls', 'gpu_calls', 'qualification_calls')):
        raise ValueError('Probe scope differs')
    return dict(runtime_status=value['status'],
                exact_python=value.get('identity', {}).get('python') == p.EXPECTED,
                scientific_admission=False)


def main():
    p.check()
    submission = p.read(p.BASE / 'lifecycle/SUBMISSION.json')
    if submission != dict(kernel_id=140898532, version=1, ref=p.REF):
        raise ValueError('Original CPU submission differs')
    terminal = p.read(p.BASE / 'lifecycle/TERMINAL.json')
    if terminal != dict(kernel_id=140898532, version=1, status='COMPLETE'):
        raise ValueError('Original COMPLETE terminal required')
    if OP.exists():
        raise FileExistsError('Inspect existing recovery; no automatic retry')
    from research.kaggle_adapter_20261024.account import authenticated_api
    api = authenticated_api()
    p.verify_source(p.source(api), submission)
    OP.mkdir()
    p.atomic(OP / 'INTENT.json', dict(submission=submission, terminal=terminal,
        operation='READ_EXISTING_OUTPUT_ONLY', prior_sdk_collect_failures=2,
        transport='Native TLS1.2 HTTP1.1; original native failure retained in output_recovery001',
        failure_type='SSLError', provider_submissions=0))
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    rows = []; token = ''; seen = set()
    with api.build_kaggle_client() as client:
        http = client.http_client(); http._init_session()
        http._session.send = native_list
        for unused in range(4):
            request = ApiListKernelSessionOutputRequest()
            request.user_name = 'lotus30'; request.kernel_slug = p.REF.split('/')[1]
            request.page_token = token; request.page_size = 1
            value = client.kernels.kernels_api_client.list_kernel_session_output(request).to_dict()
            rows.extend(value.get('files') or [])
            # Provider output paths are unique. Stop after finding the exact path;
            # the runtime unpack tree can otherwise create thousands of unrelated rows.
            if any(row.get('fileName') == p.OUTPUT for row in rows):
                break
            token = value.get('nextPageToken') or ''
            if not token:
                break
            if token in seen:
                raise ValueError('Repeated output cursor')
            seen.add(token)
        else:
            raise ValueError('Output paging exceeds scope')
    matches = [row for row in rows if row.get('fileName') == p.OUTPUT]
    p.atomic(OP / 'INDEX.json', dict(names=[row.get('fileName') for row in rows]))
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous original runtime receipt')
    url = matches[0]['url']
    if not url.startswith('https://') or any(c in url for c in ('\r', '\n', '"', '\\')):
        raise ValueError('Expected provider HTTPS output URL')
    target = OP / 'CPU_RUNTIME_READBACK.json'
    result = subprocess.run(['curl.exe', '--config', '-', '--silent', '--show-error',
        '--fail', '--location', '--proto', '=https', '--proto-redir', '=https',
        '--http1.1', '--tls-max', '1.2',
        '--connect-timeout', '15', '--max-time', '60', '--max-filesize', str(LIMIT),
        '--output', str(target)], input=('url = ' + quote(url) + '\n').encode(),
        capture_output=True, timeout=65)
    if result.returncode or target.stat().st_size > LIMIT:
        raise RuntimeError('Bounded output download failed; partial preserved')
    value = p.read(target)
    summary = validate_receipt(value)
    p.verify_source(p.source(api), submission)
    result = dict(status='EXACT_TERMINAL_CPU_OUTPUT_COLLECTED', submission=submission,
        output=str(target), output_sha256=p.sha(target), output_bytes=target.stat().st_size,
        provider_submissions=0, **summary)
    p.atomic(OP / 'ACCEPTANCE.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps(dict(status='READBACK_INCOMPLETE', error_type=type(error).__name__)))
        raise SystemExit(1)
