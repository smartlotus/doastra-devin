"""Exact original Smol SDK factory, read-only account/proof with explicit paths.

No credential refresh, allocation, release, kernel or ticket creation. Produce a
fresh host-only SDK snapshot with the existing producer before calling prove.
"""
import argparse
from datetime import timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRANSPORT = ROOT / 'reports/smolvla_base250_20261023_readback_fix/transport_v3.py'
TRANSPORT_SHA = 'd4d763ba507c90f2ff078bd96b874a186955de07881e1d353b3512a5604b52e9'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_factory():
    if sha(TRANSPORT.read_bytes()) != TRANSPORT_SHA:
        raise ValueError('Original Smol factory changed')
    spec = importlib.util.spec_from_file_location('smol_admission040_original_factory', TRANSPORT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observe(snapshot, *, proof=False, factory=None, clock=time.time):
    snapshot = Path(snapshot).resolve()
    snapshot.relative_to(ROOT)
    raw = snapshot.read_bytes()
    result = dict(status='FAILED_NO_AUTOMATIC_RETRY', epoch=clock(),
        snapshot_sha256=sha(raw), snapshot_path=str(snapshot), transport_sha256=TRANSPORT_SHA,
        control_POSTs=0, refresh_POSTs=0, VM_calls=0, cold_refresh_attempts=0, account_GETs=0)
    client = None
    credentials = None
    original_refresh = None
    try:
        factory = factory or load_factory()
        client = factory.account(snapshot, allow_post=False)
        credentials = client.session.session.credentials
        original_refresh = credentials.refresh
        def forbid_refresh(*args, **kwargs):
            result['cold_refresh_attempts'] += 1
            raise RuntimeError('Cold refresh forbidden')
        credentials.refresh = forbid_refresh
        result['stage'] = 'SNAPSHOT_VALIDITY_CHECK'
        if not credentials.valid or credentials.expiry is None:
            raise RuntimeError('Valid existing SDK snapshot required')
        expiry = credentials.expiry
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        result['actual_expiry_epoch'] = expiry.timestamp()
        if expiry.timestamp() < clock() + (2700 if proof else 30):
            raise RuntimeError('Insufficient actual SDK validity')
        result['selected_route'] = factory.route_label()
        result['stage'] = 'READONLY_ACCOUNT_GET'
        result['account_GETs'] += 1
        assignments = client.list_assignments()
        result['endpoints'] = [value.endpoint for value in assignments]
        result['assignment_count'] = len(assignments)
        if not proof:
            result['account_GETs'] += 1
            usage = client.get_consumption_user_info()
            result.update(paid_compute_units_balance=float(usage.paid_compute_units_balance),
                          consumption_rate_hourly=float(usage.consumption_rate_hourly),
                          L4_available='NOT_PROVEN_BY_ACCOUNT_INVENTORY',
                          status='READONLY_ACCOUNT_OBSERVED')
        else:
            result['status'] = 'EXACT_SNAPSHOT_FACTORY_GET_PASS'
    except Exception as error:
        result.update(status='FAILED_NO_AUTOMATIC_RETRY', error_type=type(error).__name__)
    finally:
        if credentials is not None and original_refresh is not None:
            credentials.refresh = original_refresh
        if client is not None:
            try:
                client.session.close()
            except Exception as error:
                result.update(status='FAILED_NO_AUTOMATIC_RETRY', close_error_type=type(error).__name__)
        if snapshot.read_bytes() != raw:
            result.update(status='FAILED_NO_AUTOMATIC_RETRY', error_type='SnapshotChanged')
        if result['cold_refresh_attempts']:
            result['status'] = 'FAILED_NO_AUTOMATIC_RETRY'
    return result


def prove(snapshot, receipt, **kwargs):
    receipt = Path(receipt).resolve()
    receipt.relative_to(ROOT)
    # Reserve before any credential read or account operation; no old proof overwrite.
    with receipt.open('x', encoding='utf-8') as out:
        result = observe(snapshot, proof=True, **kwargs)
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('account', 'prove'):
        p = sub.add_parser(command)
        p.add_argument('--snapshot', type=Path, required=True)
        if command == 'prove':
            p.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    value = prove(args.snapshot, args.receipt) if args.command == 'prove' else observe(args.snapshot)
    print(json.dumps(value))
    return 0 if value['status'] in ('READONLY_ACCOUNT_OBSERVED', 'EXACT_SNAPSHOT_FACTORY_GET_PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
