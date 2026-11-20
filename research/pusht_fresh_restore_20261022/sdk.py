"""Reuse the qualified R6 host transport with a separate, exact fresh-VM scope."""
from pathlib import Path
import hashlib
import json
import sys
import time

from research.pusht_min_train_20261021 import sdk_runtime_r6_windows as base
from scripts.colab_cli_20261020.allocation_intent import record, read

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/pusht_fresh_restore_20261022'
LOCAL = ROOT / '.runtime/pusht_fresh_restore_20261022/attempt001'
REPORT = ROOT / 'reports/pusht_fresh_restore_20261022/attempt001'
ALIAS = 'pusht-mainline-act-fresh-t4-20261022-a1'


def grant():
    c, ticket = read(PLAN/'CONTRACT.json'), read(PLAN/'PUBLIC_TICKET.json')
    identity = hashlib.sha256(json.dumps({k:v for k,v in c.items() if k!='contract_id'},
                    sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if (c['contract_id']!=identity or ticket['contract_id']!=identity
            or ticket['task_id']!='PUSHT-MIN-FRESH-RESTORE'
            or ticket['status'] not in ('PUSHT_FRESH_RESTORE_ADMITTED','PUSHT_MIN_TRAIN_ADMITTED')
            or ticket['owner_thread']!='01a1425a-d16e-7612-a366-4d9ce6d6d060'
            or ticket['user_time_cap']!='NO_USER_CAP' or ticket['user_CU_cap']!='NO_USER_CAP'
            or ticket['policy_mode']!='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'):
        raise ValueError('Exact new fresh-VM source/workload/resource admission required')
    for name, digest in c['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Fresh-VM frozen source drift: '+name)
    return c


def bind_local_scope():
    # Module globals are changed only in this new dedicated CLI process. The
    # closed R6 files, persistent receipts, alias and controller are untouched.
    base.LOCAL, base.PLAN, base.ALIAS = LOCAL, PLAN, ALIAS
    base.grant = grant


def main():
    bind_local_scope()
    if sys.argv[1]=='verify-final':
        import importlib.util
        from research.pusht_min_train_20261021.windows_route_r6 import plain_session
        c=read(PLAN/'CONTRACT.json'); receipt=read(REPORT/'FINAL_PROVIDER_RECEIPT.json')
        release=read(LOCAL/'RELEASE.json')
        if release['status']!='RELEASE_CONFIRMED':raise ValueError('Exact new VM release required')
        spec=importlib.util.spec_from_file_location('fresh_readback_transport',ROOT/c['transport_path'])
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for attempt in range(2):
            api=module.DriveAPI(module.ShortAuth(base.PARENT_LOCAL/'private/bootstrap_access.json'),session=plain_session())
            try:
                count=api.verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])
                break
            except Exception as exc:
                record(REPORT/('READBACK_GET_ERROR_'+str(attempt+1)+'.json'),dict(
                       error_type=type(exc).__name__,observed_wall=time.time(),operation='GET_ONLY'))
                transient=(type(exc).__name__=='SSLError' or str(exc)=='PROVIDER_IO_UNKNOWN_RECONCILE_NO_AUTOMATIC_WRITE_RETRY')
                if attempt==1 or not transient:raise
                time.sleep(2)
            finally:
                api.session.close()
        if count!=receipt['bytes']:raise ValueError('Fresh result byte count differs')
        record(REPORT/'INDEPENDENT_FINAL_READBACK.json',dict(status='FULL_SHA_PROVIDER_READBACK_AFTER_VM_RELEASE',
               **{k:receipt[k] for k in ('file_id','bytes','sha256')},observed_wall=time.time()))
        return
    base.main()


if __name__=='__main__':
    main()
