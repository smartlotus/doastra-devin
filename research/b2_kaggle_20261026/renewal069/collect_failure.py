"""Bounded, read-only exact-v1 failure evidence collection; no replay."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time
import requests
from research.kaggle_adapter_20261024.transport067.sdk_tls12 import TLS12Adapter

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'reports/b2_kaggle_20261026/renewal069/collect002'
NATIVE = 'b2_hold011_once/project/reports/b2_kaggle_20261026/hold006/native_run/'
MEMBERS = [
    'b2-control024-4403c1e5e3ef42578eac2295ffc5ea02/WORKER_EXIT.json',
    'b2_hold011_once/FAILED_NO_REPLAY.json',
    'b2_hold011_once/logs/SCIENCE_PROCESS.json',
    NATIVE + 'UNKNOWN.json', NATIVE + 'CALLS.jsonl',
    NATIVE + 'units/hold005_root944095_original_place/PROPOSALS.jsonl',
    NATIVE + 'units/hold005_root944095_original_place/INITIAL.json',
    NATIVE + 'OPENED.json', NATIVE + 'EXECUTION_BINDING.json',
    NATIVE + 'ENVIRONMENT_IDENTITY.json',
    'b2_hold011_once/SETUP_ACCOUNTING.json',
    'b2_hold011_once/logs/ENVIRONMENT.json',
]

def main():
    BASE.mkdir(exist_ok=False)
    result = dict(kernel_id=141364427, version=1, ref='lotus30/b2-hold-eight-attempts011',
                  read_only=True, automatic_replay=False, files=[], budget_seconds=300)
    started = time.monotonic()
    original = requests.Session.__init__
    def initialize(session, *args, **kwargs):
        original(session, *args, **kwargs)
        session.mount('https://', TLS12Adapter())
    requests.Session.__init__ = initialize
    send = requests.Session.send
    def bounded_send(session, request, **kwargs):
        if time.monotonic() - started > 290: raise TimeoutError('COLLECTION_BOUND')
        kwargs['timeout'] = (10, 20)
        kwargs['verify'] = True
        return send(session, request, **kwargs)
    requests.Session.send = bounded_send
    try:
        from research.kaggle_adapter_20261024.account import authenticated_api
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            api = authenticated_api()
            request = ApiListKernelSessionOutputRequest()
            request.user_name = 'lotus30'
            request.kernel_slug = 'b2-hold-eight-attempts011'
            request.version_label = 'v1'
            request.page_size = 100
            with api.build_kaggle_client() as client:
                listing = client.kernels.kernels_api_client.list_kernel_session_output(request)
        rows = {item.file_name: item for item in listing.files}
        if len(rows) != len(listing.files): raise ValueError('DUPLICATE_MEMBERS')
        if not all(name in rows for name in MEMBERS): raise ValueError('TARGET_NOT_ON_FIRST_PAGE')
        result['index_has_next_page'] = bool(listing.next_page_token)
        result['complete_inventory_claimed'] = False
        total = 0
        for ordinal, name in enumerate(MEMBERS):
            with requests.Session() as session:
                session.trust_env = False
                with session.get(rows[name].url, stream=True, allow_redirects=False) as response:
                    if response.status_code != 200: raise ValueError('OUTPUT_HTTP_' + str(response.status_code))
                    content = bytearray()
                    for chunk in response.iter_content(16384):
                        content.extend(chunk)
                        if len(content) > 2 * 1024**2 or total + len(content) > 20 * 1024**2:
                            raise ValueError('EVIDENCE_SIZE_BOUND')
                        if time.monotonic() - started > 290: raise TimeoutError('COLLECTION_BOUND')
                    raw = bytes(content)
            # Outputs are small structured, sanitized worker records; refuse accidental credentials.
            lower = raw.lower()
            if any(term in lower for term in (b'ya29.', b'kgat_', b'"access_token":', b'"refresh_token":')):
                raise ValueError('PRIVATE_CONTENT_REFUSED')
            target = BASE / (str(ordinal).zfill(2) + '_' + Path(name).name)
            target.write_bytes(raw)
            total += len(raw)
            result['files'].append(dict(member=name, path=target.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        result['status'] = 'SELECTED_EXACT_V1_EVIDENCE_COLLECTED'
    except Exception as error:
        result.update(status='COLLECTION_STOPPED_NO_RETRY', error_type=type(error).__name__)
    result['elapsed_seconds'] = time.monotonic() - started
    (BASE / 'RESULT.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result))

if __name__ == '__main__': main()
