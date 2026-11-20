"""Freeze the authorized one-attempt Can diagnostic and stage private input.

No dataset or kernel creation. Actual provider responses are recorded later.
"""
import json
import os
from pathlib import Path
import time

from research.can_kaggle_20261026.dispatch032 import root_actions as a
from research.can_kaggle_20261026.dispatch032.provider_compat import absent
from research.kaggle_adapter_20261024.account import authenticated_api
from scripts.colab_maintenance_20261021.runtime.capture import protect

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime/can_live035'
KERNEL = 'lotus30/can-reset-successor035'
INPUT = 'lotus30/can-reset-successor035-input'


def main():
    if BASE.exists():
        raise FileExistsError('Original live preparation exists; reconcile only')
    api = authenticated_api()
    absent(api, 'dataset', INPUT)
    absent(api, 'kernel', KERNEL)
    token_path = ROOT / '.runtime/drive_transport_20261021/private/short/access-can.json'
    token = a.read(token_path)
    now = time.time()
    # These are Root's fixed dispatch windows, not a claimed provider lease.
    hard = now + 2400
    if token['expires_at_epoch'] <= hard + 60:
        raise ValueError('Existing actual token cannot cover frozen work')
    os.umask(0o077)
    BASE.mkdir(mode=0o700)
    protect(BASE)
    contract = a.read(a.OLD / 'packet/CONTRACT_CANDIDATE.json')
    grant = dict(job=contract['job'], endpoint=KERNEL, max_allocations=1,
                 native_seconds_cap=605, expires_at_epoch=hard,
                 authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
                 kind='ROOT_AUTHORIZED_FINITE_BATCH_RESERVATION_NOT_PROVIDER_ALLOCATION')
    a.save(BASE / 'GRANT.json', grant)
    contract.update(endpoint=KERNEL, resource_grant_sha256=a.sha(BASE / 'GRANT.json'),
        created_epoch=now, restore_deadline_epoch=now+900,
        stop_new_native_epoch=now+1505, sync_deadline_epoch=now+2100,
        release_trigger_epoch=now+2200, hard_deadline_epoch=hard,
        hard_deadline_kind='ROOT_ABSOLUTE_FINITE_BATCH_WORK_BOUND',
        provider_lease_status='NOT_SUBMITTED',
        activation_mechanism='Private finite Kaggle batch; actual version via external owner DISCOVER',
        runtime_revision='CLOUD026_OWNER027_DISPATCH032_ROOT035')
    a.save(BASE / 'CONTRACT.json', contract)
    stage = a.prepare(BASE / 'stage', kernel_ref=KERNEL, input_ref=INPUT,
        contract_path=BASE / 'CONTRACT.json', grant_path=BASE / 'GRANT.json',
        restore_config_path=ROOT / 'reports/can_kaggle_20261026/cloud026/RESTORE_CONFIG.template.json',
        token_file=token_path, token_expires_at_epoch=token['expires_at_epoch'],
        exit_deadline_epoch=now+1520, total_seconds=2400)
    a.save(BASE / 'PREPARED.json', dict(status='PRIVATE_STAGED_NOT_PUBLISHED',
        kernel_ref=KERNEL, input_ref=INPUT, created_at_epoch=now,
        hard_deadline_epoch=hard, source_backup='7656bd798331c5eba5aa3040696ea5ba8050c377',
        input_bytes=sum(row['bytes'] for row in stage['files'].values()),
        native_seconds_cap=605, submissions=0))
    print(json.dumps(a.read(BASE / 'PREPARED.json')))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps(dict(status='PREPARATION_NOT_COMPLETED', error_type=type(error).__name__)))
        raise SystemExit(1)
