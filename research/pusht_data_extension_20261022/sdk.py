"""One new CPU scope using the qualified Windows account/Contents/WSS transport."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import time
import uuid
from research.pusht_min_train_20261021 import sdk_runtime_r6_windows as base
from scripts.colab_cli_20261020.allocation_intent import record,read

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/pusht_data_extension_20261022'
LOCAL=ROOT/'.runtime/pusht_data_extension_20261022/attempt001'
REPORT=ROOT/'reports/pusht_data_extension_20261022/attempt001'
ALIAS='pusht-mainline-data32-cpu-20261022-a1'
_base_configure=base.configure


def configure():
    from datetime import datetime,timezone
    from types import SimpleNamespace
    from filelock import FileLock
    from .runtime.m2_common import write
    # Serialize the existing task-local Colab credential refresh. This is not
    # the shared Drive master, which remains behind S's separate writer API.
    with FileLock(str(base.PARENT_LOCAL/'private/sdk/auth_refresh.lock'),timeout=30):
        state=_base_configure()
    original=state.store
    class Store:
        def add(self,value):return original.add(value)
        def get(self,name):
            with FileLock(str(LOCAL/'private/proxy_refresh.lock'),timeout=30):
                value=original.get(name)
                if value is None:return None
                if value.token_expires_at is None or (value.token_expires_at-datetime.now(timezone.utc)).total_seconds()<600:
                    rows=[x for x in state.client.list_assignments() if x.endpoint==value.endpoint]
                    if len(rows)!=1:raise ValueError('Exact own endpoint unavailable during proxy refresh')
                    info=rows[0].runtime_proxy_info;old=value.token_expires_at
                    value.token,value.url,value.token_expires_at=info.token,info.url,info.expires_at()
                    if (value.token_expires_at-datetime.now(timezone.utc)).total_seconds()<600:
                        raise ValueError('Provider did not supply usable renewed proxy credentials')
                    write(LOCAL/'private/session.json',value.model_dump(mode='json'),replace=True)
                    record(REPORT/('PROXY_REFRESH_'+str(time.time_ns())+'.json'),dict(endpoint=value.endpoint,
                        old_expiry=None if old is None else old.timestamp(),new_expiry=value.token_expires_at.timestamp(),
                        provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK',allocation_POSTs=0))
                return value
    return SimpleNamespace(client=state.client,store=Store())


def grant():
    c=read(PLAN/'EXECUTION_CONTRACT.json');t=read(PLAN/'PUBLIC_TICKET.json')
    digest=hashlib.sha256(json.dumps({k:v for k,v in c.items() if k!='contract_id'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if (c['contract_id']!=digest or t['contract_id']!=digest or not c['execution_authorized']
            or t['task_id']!='PUSHT-DATA-EXT32' or t['status'] not in ('PUSHT_DATA_EXT32_ADMITTED','LAUNCH_ADMITTED_TO_ORIGINAL_OWNER')
            or t['owner_thread']!='01a1425a-d16e-7612-a366-4d9ce6d6d060'
            or t['user_time_cap']!='NO_USER_CAP' or t['user_CU_cap']!='NO_USER_CAP'):
        raise ValueError('Exact new CPU source/scope admission required')
    if [u['root'] for u in c['collection_units']]!=list(range(2036205000,2036205032)):
        raise ValueError('Reviewed fixed32 roots changed')
    for path,expected in c['source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen source drift: '+path)
    from .runtime.m2_common import quota_admission
    quota_admission(t,c['capacity']['provider_required_free_bytes'])
    return c


def bind(state,intent,value):
    from colab_cli.client import Accelerator,Variant
    from colab_cli.state import SessionState
    rows=[x for x in state.client.list_assignments() if x.endpoint==value.endpoint]
    if len(rows)!=1 or rows[0].accelerator!=Accelerator.NONE:raise ValueError('Exact assignment is not CPU')
    info=value.runtime_proxy_info
    state.store.add(SessionState(name=ALIAS,endpoint=value.endpoint,token=info.token,url=info.url,
                    token_expires_at=info.expires_at(),variant=Variant.DEFAULT.value,
                    accelerator=Accelerator.NONE.value,machine_shape=rows[0].machine_shape.name))
    record(LOCAL/'ALLOCATION.json',dict(intent,endpoint=value.endpoint,
           proxy_credential_expires_at=info.expires_at().timestamp(),hard_deadline=None))
    print(json.dumps(dict(status='EXACT_CPU_BOUND',endpoint=value.endpoint)))


def assign_once(state):
    from colab_cli.client import Accelerator,Variant
    c=grant();base.verify_owner(read(LOCAL/'OWNER.json'))
    intent=dict(contract_id=c['contract_id'],notebook_uuid=str(uuid.uuid4()),alias=ALIAS,
                accelerator='NONE',requested_wall=time.time(),policy_mode=c['policy_mode'],
                provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK')
    record(LOCAL/'INTENT.json',intent)
    value=state.client.assign(uuid.UUID(intent['notebook_uuid']),variant=Variant.DEFAULT,accelerator=Accelerator.NONE,shape=None)
    record(LOCAL/'private/ASSIGNMENT_RETURN.json',value.model_dump(mode='json',by_alias=True))
    bind(state,intent,value)


def configure_scope():
    base.LOCAL,base.PLAN,base.ALIAS=LOCAL,PLAN,ALIAS
    base.grant,base.assign_once,base.bind=grant,assign_once,bind
    base.configure=configure


def main():
    configure_scope()
    if sys.argv[1]=='reconcile':
        from colab_cli.client import Accelerator,Variant,Assignment
        state=base.configure();intent=read(LOCAL/'INTENT.json')
        value=state.client._get_assignment(uuid.UUID(intent['notebook_uuid']),variant=Variant.DEFAULT,accelerator=Accelerator.NONE,shape=None)
        record(LOCAL/'private/RECONCILE_RETURN.json',value.model_dump(mode='json',by_alias=True))
        if isinstance(value,Assignment):
            if (LOCAL/'ALLOCATION.json').exists():
                if read(LOCAL/'ALLOCATION.json')['endpoint']!=value.endpoint:raise ValueError('Same UUID returned another endpoint')
            else:bind(state,intent,value)
        return
    if sys.argv[1]=='verify-final':
        from research.pusht_min_train_20261021.windows_route_r6 import plain_session
        c=read(PLAN/'EXECUTION_CONTRACT.json');receipt=read(REPORT/'FINAL_PROVIDER_RECEIPT.json')
        if read(LOCAL/'RELEASE.json')['status']!='RELEASE_CONFIRMED':raise ValueError('Exact release required')
        spec=importlib.util.spec_from_file_location('ext32_readback',ROOT/c['transport_path'])
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        api=module.DriveAPI(module.ShortAuth(base.PARENT_LOCAL/'private/bootstrap_access.json'),session=plain_session())
        count=api.verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])
        if count!=receipt['bytes']:raise ValueError('Final evidence length differs')
        record(REPORT/'INDEPENDENT_FINAL_READBACK.json',dict(status='FULL_SHA_PROVIDER_READBACK_AFTER_VM_RELEASE',
               **{k:receipt[k] for k in ('file_id','bytes','sha256')},observed_wall=time.time()))
        return
    base.main()


if __name__=='__main__':main()
