"""M2-specific finite-policy and mailbox primitives; no network on import."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
import time

ROOT = next((p for p in Path(__file__).resolve().parents if (p/'.git').exists()), Path.cwd())
PLAN = ROOT / 'plans/pusht_data_extension_20261022'
LOCAL = ROOT / '.runtime/pusht_data_extension_20261022/attempt001'
REPORT = ROOT / 'reports/pusht_data_extension_20261022/attempt001'
SESSION = 'pusht-mainline-data32-cpu-20261022'
OWNER = '01a1425a-d16e-7612-a366-4d9ce6d6d060'
PUBLIC = ROOT / ('webhelp/doastraforgpt_round2_colab_20261020/'
                 'doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021')
PRECISION = 'get_consumption_user_info.paid_compute_units_balance'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.pending') if replace else path
    with temporary.open('xb') as stream:
        stream.write((json.dumps(value, indent=2, allow_nan=False)+'\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)


def message(value):
    require('message_id' not in value, 'Message identity already present')
    return dict(value, message_id=digest(value))


def verify_message(value, contract_id, endpoint):
    require(value['message_id'] == digest({k: v for k, v in value.items() if k != 'message_id'})
            and value['contract_id'] == contract_id and value['endpoint'] == endpoint,
            'Mailbox integrity or ownership differs')
    return value


def root_reservation(*, now, collection_started, lease_deadline, pending, cost):
    if pending:return 'UNCONFIRMED_RAW_BACKPRESSURE'
    if not cost.get('continue_work') or not cost.get('allow_root'):return 'EXPLICIT_OWNER_OR_PROVIDER_STOP'
    if lease_deadline is not None and math.isfinite(lease_deadline) and lease_deadline-now<3180:
        return 'OBSERVED_PROVIDER_LEASE_CANNOT_COVER_ROOT_AND_CLOSEOUT'
    return 'ADMIT'


def may_open(*, now, collection_started, lease_deadline, token_expiry, pending, cost):
    reason=root_reservation(now=now,collection_started=collection_started,lease_deadline=lease_deadline,pending=pending,cost=cost)
    if reason!='ADMIT':return reason
    if token_expiry-now<2700:return 'ACCESS_CANNOT_COVER_NATIVE_AUDIT_SYNC_PLUS120S'
    return 'ADMIT'


def short_credential(path, expected_sha, minimum_expiry):
    require(sha(path) == expected_sha, 'Access publication SHA differs')
    value = read(path)
    require(set(value) == {'access_token', 'expires_at_epoch', 'scopes'}, 'Only access-only credentials accepted')
    require(type(value['expires_at_epoch']) in (int, float)
            and math.isfinite(value['expires_at_epoch']) and value['expires_at_epoch'] >= minimum_expiry,
            'Actual access lifetime is insufficient')
    require(isinstance(value['access_token'], str) and value['access_token'], 'No access credential')
    require(set(value['scopes'])=={'https://www.googleapis.com/auth/drive.readonly',
                                 'https://www.googleapis.com/auth/drive.file'}, 'Frozen granted scopes differ')
    return value


def quota_admission(ticket, required_bytes):
    require(ticket.get('provider_quota_admitted') is True and ticket.get('provider_quota_evidence_ref'),
            'Actual provider capacity admission missing')
    available=ticket.get('provider_available_bytes')
    if available is None:
        require(ticket.get('provider_quota_mode')=='PROVIDER_REPORTED_UNLIMITED',
                'Unknown quota is not zero or an invented unlimited capacity')
    else:
        require(type(available) is int and available>=required_bytes,'Insufficient observed provider capacity')
