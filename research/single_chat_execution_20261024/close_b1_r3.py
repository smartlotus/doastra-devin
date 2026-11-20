"""Read closed R3 evidence and hand off only its exact endpoint release.

Uses the established B1 recovery-closeout pattern; never patches lifecycle
liveness, replays cloud computation, or modifies the original binding.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'reports/branch1_fresh120_prepare_20261024'
sys.path.insert(0, str(BASE/'host'))
sys.path.insert(1, str(ROOT))
from plan import validate
import direct_transport_v1 as direct
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import _revision, process_observation
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
from scripts.colab_maintenance_20261021.storage.readonly_drive import create
from scripts.colab_maintenance_20261021.runtime.capture import protect
from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def main():
    run = BASE/'run001'
    ticket = ROOT/read(BASE/'ADMISSION_RECEIPT.json')['event']['ticket_file']
    b, _, _ = validate(BASE/'HOST_BINDING.json', ticket, require_access=False)
    intent, before = _revision(run, b['owner_thread'], b['scientific_task_id'])
    owned = read(run/'BINDING.json')
    for key in ('owner_thread','run_id','notebook_uuid','controller','contract_sha256','ticket_sha256'):
        if owned[key] != intent[key]:raise ValueError('Original creation identity differs')
    if owned['contract_sha256'] != sha(BASE/'HOST_BINDING.json') or owned['ticket_sha256'] != sha(ticket):
        raise ValueError('Original admission differs')
    guard = read(run/'guard/OWNER.json')
    child = read(run/'guard/CONTROLLER_STARTED.json')['child']
    if guard != owned['controller']:raise ValueError('Original guard differs')
    observations = [process_observation(v) for v in (guard,child)]
    if any(v['status'] not in ('ABSENT','IDENTITY_MISMATCH') for v in observations):
        raise ValueError('Prior controller may still own this run')
    proof = owned['capture'];raw = Path(proof['private_path']).read_bytes()
    if len(raw)!=proof['bytes'] or hashlib.sha256(raw).hexdigest()!=proof['sha256']:
        raise ValueError('Original SDK capture differs')
    if json.loads(raw)['endpoint']!=owned['endpoint'] or owned['endpoint'] in before:
        raise ValueError('No exact originally new endpoint proof')
    observation = read(run/'reconcile_1792778434039666000/OBSERVATION.json')
    final = observation['files']['FINAL.json'];ended=observation['files']['JOB_EXIT.json']
    expected = dict(endpoint=owned['endpoint'], notebook_uuid=owned['notebook_uuid'], task_id=b['scientific_task_id'])
    if any(final.get(k)!=v for k,v in expected.items()):raise ValueError('Closed job identity differs')
    if (final['status']!='CPU_DATA_PREPARATION_PROVIDER_SAVED' or final['provider_write_pending']
            or ended['exit_code']!=0 or not ended['stdout_closed']
            or ended['child']['boot_id']!=final['remote_boot_id']
            or any(final[k]!=0 for k in ('native_calls','model_calls','optimizer_updates'))):
        raise ValueError('Cloud task is not successfully closed and durable')
    out=run/'closeout_recovery001';private=out/'.private';private.mkdir(parents=True,exist_ok=False);protect(private)
    http=direct.plain_session()
    api=create(ROOT/b['drive_transport_path'], b['original_drive_transport_sha256'], b['access_path'],session=http)
    reads=[]
    def get(ref,name):
        if (ref['line']!='b1' or ref['parent_id']!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
                or not ref['generation'].startswith('b1-data120-'+owned['notebook_uuid']+'-')
                or not 0<ref['bytes']<=2*1024**2):raise ValueError('Scoped small provider object required')
        p=out/name
        with p.open('xb') as f:count=api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
        if count!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Provider bytes differ')
        reads.append(dict(reference=ref,path=p.relative_to(ROOT).as_posix()))
        return read(p)
    durable=get(observation['files']['FINAL_PROVIDER_RECEIPT.json'],'PROVIDER_FINAL.json')
    if durable!=final:raise ValueError('Independent provider final differs')
    transform=get(final['outputs']['TRANSFORM_RESULT.json'],'TRANSFORM_RESULT.json')
    monitor=get(final['outputs']['INPUT_MONITOR9_READBACK.json'],'INPUT_MONITOR9_READBACK.json')
    admission=get(final['outputs']['portable/ADMISSION.json'],'ADMISSION.json')
    stats=get(final['outputs']['portable/STATS.json'],'STATS.json')
    base_ids=get(final['outputs']['portable/BASE30_IDS.json'],'BASE30_IDS.json')
    if (transform['export']['qualified'],transform['export']['base'])!=(120,30):raise ValueError('Data counts differ')
    artifact=final['outputs']['portable.tar.gz']
    if (transform['bundle']['archive_sha256']!=artifact['sha256']
            or transform['bundle']['archive_bytes']!=artifact['bytes']
            or transform['bundle']['actual_reader']['status']!='PASS_ACTUAL_FIXED_WORKER_INPUT_READER'
            or monitor['status']!='PASS' or monitor['logical_fullreads']!=1):raise ValueError('Data reader/proof differs')
    save(out/'PRE_RELEASE_AUDIT.json',dict(status='CLOSED_DATA_AND_SMALL_PROVIDER_OBJECTS_VERIFIED',
        source_verified=120,base=30,artifact=artifact,small_provider_reads=reads,
        large_archive_full_SHA_readback='CLOUD_PRODUCER_VERIFIED; not downloaded to local',
        model_native_optimizer=0,old_controller_observations=observations))
    for name,v in [('REMOTE_FINAL.json',final),('REMOTE_JOB_EXIT.json',ended)]:save(run/name,v)
    load_sdk();from colab_cli.client import Assignment,Variant,Accelerator,Shape
    sdk=read(b['sdk_credential_path'])
    from datetime import datetime,timezone
    expires=datetime.fromisoformat(sdk['expiry'].replace('Z','+00:00')).timestamp()
    if expires<=time.time()+120:raise ValueError('Current host-only SDK snapshot required')
    account=direct.plain_session();account.headers['Authorization']='Bearer '+sdk['token']
    request=account.request;posts={'count':0}
    def restricted(method,url,**kwargs):
        if method.upper()=='POST':
            if urlsplit(url).path!='/tun/m/unassign/'+owned['endpoint'] or posts['count']!=0:
                raise ValueError('Only one original endpoint release is permitted')
            posts['count']+=1
        return request(method,url,**kwargs)
    account.request=restricted
    client=direct.account(None,http_session=account,allow_post=True)
    current=client._get_assignment(uuid.UUID(owned['notebook_uuid']),variant=Variant.DEFAULT,accelerator=Accelerator.NONE,shape=Shape(0))
    if not isinstance(current,Assignment) or current.endpoint!=owned['endpoint']:
        raise ValueError('Original UUID does not resolve to exact endpoint')
    me=identity(os.getpid())
    save(run/'RELEASE_HANDOFF.json',dict(previous_guard=guard,previous_child=child,new_owner=me,
        endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],epoch=time.time(),
        authority='Standing save/release authorization and human single-chat takeover',
        original_records_preserved=True,source_sha256=sha(__file__),original_exit_cause='UNKNOWN'))
    save(run/'RECOVERY_RELEASE_REQUEST.json',dict(endpoint=owned['endpoint'],epoch=time.time(),maximum_control_POSTs=1))
    error=None
    try:client.unassign(owned['endpoint'])
    except Exception as e:error=type(e).__name__
    inventory=client.list_assignments();absent=all(x.endpoint!=owned['endpoint'] for x in inventory)
    release=dict(status='RELEASE_CONFIRMED' if absent else 'RELEASE_UNKNOWN',endpoint=owned['endpoint'],
        notebook_uuid=owned['notebook_uuid'],error_type=error,observed_epoch=time.time(),control_POSTs=posts['count'],
        cloud_self_release_verified=False,recovery_owner=me)
    save(run/'RECOVERY_RELEASE_RESULT.json',release)
    account.close();http.close()
    if absent:
        save(run/'FINAL_ACCEPTANCE.json',dict(status='B1_DATA120_PROVIDER_SAVED_RELEASED',**expected,
            final=final,transform=transform,provider_final=observation['files']['FINAL_PROVIDER_RECEIPT.json'],
            independent_small_metadata_objects=6,large_archive_durability='CLOUD_PRODUCER_FULL_BYTE_SHA256',
            release=release,formal_models_completed=0,optimizer_updates=0,recovered_after_host_exit=True,
            allocation_to_release_seconds=release['observed_epoch']-owned['requested_epoch'],
            post_compute_holding_seconds=release['observed_epoch']-ended['epoch']))
    print(json.dumps(dict(status='B1_DATA120_PROVIDER_SAVED_RELEASED' if absent else 'RELEASE_UNKNOWN',
        selected=120,base=30,archive_bytes=artifact['bytes'],release=release,formal_models=0)))


if __name__=='__main__':main()
