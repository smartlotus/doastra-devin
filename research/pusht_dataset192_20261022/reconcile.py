"""Fetch immutable terminal evidence and reconcile all144 raw audit receipts."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import importlib.util
import json
import tarfile
import time
from .admission import selection
from research.pusht_min_train_20261021.windows_route_r6 import plain_session

ROOT=Path(__file__).resolve().parents[2]
COLLECT=ROOT/'reports/pusht_data_extension_20261022/attempt001'
OUTPUT=ROOT/'reports/pusht_dataset192_20261022'


def read(path):return json.loads(path.read_text(encoding='utf8'))


def run():
    if not (COLLECT/'CONTROLLER_EXIT.json').exists():
        return dict(status='WAIT_EXISTING_COLLECTION_TERMINAL',data_admitted=False)
    contract=read(ROOT/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json')
    receipt=read(COLLECT/'FINAL_PROVIDER_RECEIPT.json');exit_receipt=read(COLLECT/'CONTROLLER_EXIT.json')
    release=exit_receipt['release']
    if release['status']!='RELEASE_CONFIRMED' and (COLLECT/'RELEASE_RECOVERY_001.json').exists():
        recovery=read(COLLECT/'RELEASE_RECOVERY_001.json')
        if recovery['endpoint']!=release['endpoint']:raise ValueError('Recovery release endpoint differs')
        release=recovery
    if release['status']!='RELEASE_CONFIRMED':raise ValueError('Prior exact CPU release not confirmed')
    independent=read(COLLECT/'INDEPENDENT_FINAL_READBACK.json')
    for key in ('file_id','bytes','sha256'):
        if receipt[key]!=independent[key]:raise ValueError('Terminal provider binding differs')
    spec=importlib.util.spec_from_file_location('dataset192_readonly',ROOT/contract['transport_path'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    access=ROOT/'.runtime/pusht_min_train_20261021/private/bootstrap_access.json'
    def get(ref,maximum):
        if ref['bytes']>maximum:raise ValueError('Evidence download exceeds fixed metadata bound')
        for attempt in range(3):
            api=module.DriveAPI(module.ShortAuth(access),session=plain_session());buffer=BytesIO()
            try:
                count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],output=buffer)
                if count!=ref['bytes']:raise ValueError('Evidence byte count differs')
                return buffer.getvalue()
            except Exception:
                if attempt==2:raise
                time.sleep(1)
            finally:api.session.close()
    data=get(receipt,8*1024**2);members={}
    with tarfile.open(fileobj=BytesIO(data),mode='r:') as tf:
        for item in tf:
            p=Path(item.name)
            if p.is_absolute() or '..' in p.parts or not item.isfile() or item.name in members:
                raise ValueError('Unsafe/duplicate terminal member')
            payload=tf.extractfile(item).read()
            if item.name.endswith('.json'):members[item.name]=json.loads(payload)
    result=members['RESULT.json'];owner_exit=members['OWNER_EXIT.json'];owner=members['OWNER.json']
    if (result['contract_id']!=contract['contract_id'] or owner_exit['contract_id']!=contract['contract_id']
            or owner['endpoint']!=release['endpoint'] or owner_exit['pid']!=owner['pid']):
        raise ValueError('Terminal/owner/source identity differs')
    OUTPUT.mkdir(exist_ok=True)
    # Preserve the actual terminal even if its incomplete cohort is inadmissible.
    (OUTPUT/'COHORT_TERMINAL.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result.get('all32_attempted_and_audited'):
        return dict(status='COHORT_INCOMPLETE_NOT_ADMITTED',data_admitted=False,
                    committed_new=result['committed_new'],outcomes=result['outcomes'])
    commits={};audits=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json')['audits']
    for unit in contract['collection_units']:
        ref=members['provider_receipts/root-'+str(unit['root'])+'-commit.json']
        commit=json.loads(get(ref,2*1024**2));commits[str(unit['root'])]=commit
        audits[str(unit['root'])]=commit['raw_audit']
    context=dict(terminal_result=result,collection_contract_id=contract['contract_id'],
        historical_units=read(ROOT/'plans/pusht_data_extension_20261022/HISTORY_160.json')['rows'],
        collection_units=contract['collection_units'],new_commits=commits,
        holdout_roots=list(range(2036103200,2036103248)),excluded_roots=[2036102999])
    chosen=selection(result['units'],audits,context)
    bundle=dict(status='FULL192_AUDIT_RECONCILED' if chosen else 'INSUFFICIENT_48_EACH',
        collection_contract_id=contract['contract_id'],registered=192,old_audits=112,new_audits=32,
        actual_terminal_archive=receipt,records=result['units'],audits=audits,new_commits=commits,
        selection=chosen,admission_context=context,data_arrays_exported=False,
        base24_stats_computed=False,formal_training_started=False)
    (OUTPUT/'ADMISSION_INPUTS.json').write_text(json.dumps(bundle,indent=2)+'\n')
    return {k:bundle[k] for k in ('status','registered','old_audits','new_audits','data_arrays_exported','base24_stats_computed')}


if __name__=='__main__':print(json.dumps(run()))
