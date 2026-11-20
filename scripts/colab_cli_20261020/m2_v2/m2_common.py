"""M2-specific finite-policy and mailbox primitives; no network on import."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
import time

ROOT = next((p for p in Path(__file__).resolve().parents if (p/'.git').exists()), Path.cwd())
PLAN = ROOT / 'plans/pusht_m2_collect_v2_20261021'
LOCAL = ROOT / '.runtime/pusht_m2_collect_v2_20261021'
REPORT = ROOT / 'reports/pusht_m2_collect_v2_20261021'
SESSION = 'pusht-mainline-m2-collect-v2-cpu-20261021'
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


def decimal_number(value):
    require(type(value) in (int, float, str), 'Numeric budget value required')
    try:result = Decimal(str(value))
    except InvalidOperation:raise ValueError('Invalid numeric budget') from None
    require(result.is_finite() and result >= 0, 'Finite nonnegative budget required')
    return result


def cost_decision(sample, baseline, now, prior_peak='0'):
    require(sample['precision_source'] == PRECISION and 0 <= now - sample['sample_epoch'] <= 60,
            'Fresh official raw numeric usage required; display text forbidden')
    balance, rate = decimal_number(sample['balance']), decimal_number(sample['account_total_rate_cu_hour'])
    baseline = decimal_number(baseline)
    peak = max(decimal_number(prior_peak), baseline - balance, Decimal(0))
    remaining = Decimal(2) - peak
    reason = 'WITHIN_FROZEN_BOUNDS'
    if balance > baseline:
        reason = 'REAL_CREDIT_RECONCILIATION_REQUIRED'
    elif balance > Decimal(195):
        reason = 'ROUND_CREDIT_RECONCILIATION_REQUIRED'
    elif Decimal(195) - balance >= Decimal(19):
        reason = 'ROUND_STOP_NEW_CAP'
    elif remaining <= 0:
        reason = 'M2_SHARED_CAP'
    reserve = rate * Decimal(3180) / Decimal(3600) + Decimal('.01')
    return dict(continue_work=reason == 'WITHIN_FROZEN_BOUNDS',
        allow_root=reason == 'WITHIN_FROZEN_BOUNDS' and remaining > reserve,
        reason=reason, balance=str(balance), account_rate=str(rate), peak_drawdown=str(peak),
        remaining_shared_cu=str(remaining), own_exact_fee='UNKNOWN_SHARED_ACCOUNT',
        sample_epoch=sample['sample_epoch'],precision_source=PRECISION)


def root_reservation(*, now, collection_started, lease_deadline, pending, cost):
    if pending:
        return 'UNCONFIRMED_RAW_BACKPRESSURE'
    if not cost['continue_work'] or not cost['allow_root']:
        return 'ACCOUNT_COST_STOP'
    if collection_started + 7200 - now < 2580:
        return 'COLLECTION_FULL_UNIT_RESERVATION'
    if lease_deadline - now < 3180:
        return 'LEASE_FULL_UNIT_AND_CLOSEOUT_RESERVATION'
    return 'ADMIT'


def may_open(*, now, collection_started, lease_deadline, token_expiry, pending, cost):
    reason = root_reservation(now=now, collection_started=collection_started,
                             lease_deadline=lease_deadline, pending=pending, cost=cost)
    if reason != 'ADMIT':return reason
    if cost.get('precision_source')!=PRECISION or not 0<=now-cost.get('sample_epoch',-1)<=60:
        return 'FRESH_RAW_COST_REQUIRED'
    if token_expiry - now < 2700:
        return 'ACCESS_CANNOT_COVER_NATIVE_AUDIT_SYNC_PLUS120S'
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
