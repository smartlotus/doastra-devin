"""One bounded, read-only Colab account observation (GET only).

Two GETs at most: /tun/m/ccu-info and /tun/m/assignments. No POST, no VM
creation, no assignment, no token output, no credential write. Response bodies
are reduced to non-secret scalar fields before being written to the report.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SDK_SITE = ROOT / '.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
SDK_SHA = 'af6cb28c96ac9dc3d1d1a0a7587ad87acc8e0eed36b63de301ce4b9f026755b1'
CREDENTIAL = ROOT / '.runtime/colab_cli_20261020/private/token.json'
OUT = ROOT / 'reports/project_status_20261028/colab_account_20261028'

BASE = 'https://colab.research.google.com'
PATHS = ('/tun/m/ccu-info', '/tun/m/assignments')
SECRET_HINTS = ('token', 'secret', 'authorization', 'cookie', 'credential')
# The official client sends these; without them the endpoint returns an HTML 400.
HEADERS = {'Accept': 'application/json', 'X-Colab-Client-Agent': 'colab-cli'}


def scalar_view(value, depth=0):
    """Keep non-secret scalars and short enums; drop tokens and long strings."""
    if depth > 4:
        return '<depth>'
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if any(h in str(key).lower() for h in SECRET_HINTS):
                out[str(key)] = '<redacted>'
            else:
                out[str(key)] = scalar_view(item, depth + 1)
        return out
    if isinstance(value, list):
        return [scalar_view(item, depth + 1) for item in value[:20]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value)
    return text if len(text) <= 120 else '<long-text:' + str(len(text)) + '>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[sys.argv.index('--output-name') + 1] if '--output-name' in sys.argv \
        else 'OBSERVATION.json'
    result = {'mode': 'READ_ONLY_ACCOUNT_GET_NO_POST', 'observed_epoch': time.time(),
              'sdk_path': str(SDK_SITE.relative_to(ROOT)), 'credential_present':
              CREDENTIAL.is_file(), 'headers': HEADERS, 'requests': []}
    if not CREDENTIAL.is_file():
        result['status'] = 'CREDENTIAL_ABSENT'
        (OUT / name).write_text(json.dumps(result, indent=1), encoding='utf-8')
        print(json.dumps(result))
        return
    source = SDK_SITE / 'colab_cli/client.py'
    result['sdk_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    if result['sdk_sha256'] != SDK_SHA:
        raise SystemExit('Installed Colab SDK identity differs')
    if str(SDK_SITE) not in sys.path:
        sys.path.append(str(SDK_SITE))
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession
    credentials = Credentials.from_authorized_user_file(str(CREDENTIAL))
    session = AuthorizedSession(credentials)
    session.trust_env = False
    try:
        for path in PATHS:
            row = {'path': path, 'started_epoch': time.time()}
            try:
                response = session.request('GET', BASE + path, headers=HEADERS,
                                           params={'authuser': '0'}, timeout=(5, 20))
                row['http_status'] = response.status_code
                row['bytes'] = len(response.content)
                try:
                    row['json'] = scalar_view(response.json())
                except Exception:
                    row['body_prefix'] = response.text[:80]
            except BaseException as exc:
                row['error_type'] = type(exc).__name__
            row['finished_epoch'] = time.time()
            result['requests'].append(row)
    finally:
        session.close()
    result['status'] = 'OBSERVED'
    (OUT / name).write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
