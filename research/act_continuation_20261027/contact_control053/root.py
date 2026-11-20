"""Root-only CPU052 lifecycle; import performs no authentication or provider I/O."""
import argparse
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from research.act_continuation_20261027.execution036 import root as original
from research.act_continuation_20261027.execution036 import observe as adapter
from research.act_continuation_20261027.contact_deploy052 import build

BASE=ROOT/'.runtime/act_contact_control053'
SOURCE=build.OUT/'build001'
ARCHIVE_SHA='f96566b1d8affb6bb92b91447acd6b584ccb8d695458865a3e4c26b1a0ee38cb'
PLAN_SHA='896f79c6cbc71e68aa4311b6023640c7e9d2e811d4a6f1e991439b9deac2c4e3'
PLAN=ROOT/'reports/project_status_20261028/act_contact052/PLAN003.json'
REF=build.KERNEL
INPUT=build.SUPPLEMENT
ACCESS='lotus30/act-contact-access052'
READBACK=BASE/'bootstrap/private/READBACK.json'
read,sha,save=original.read,original.sha,original.save

def boundary():
    if (ROOT/'STOP').exists() or (BASE/'STOP').exists():raise RuntimeError('STOP_REQUESTED')
    binding=read(SOURCE/'BINDING.json')
    if sha(SOURCE/'source052.bin')!=ARCHIVE_SHA or binding['archive_sha256']!=ARCHIVE_SHA or sha(PLAN)!=PLAN_SHA or binding['plan050_sha256']!=PLAN_SHA:raise ValueError('SEALED_052_CHANGED')

def configured():
    spec=importlib.util.spec_from_file_location('_contact053_original_root',original.__file__)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.BASE=BASE;m.SOURCE=SOURCE;m.KERNEL=REF;m.INPUT=INPUT;m.ACCESS=ACCESS;m.READBACK=READBACK
    m.boundary=boundary;m.check=check;m.ARCHIVE_SHA=ARCHIVE_SHA
    prior=m.bootstrap
    def bootstrap():
        b=prior();credential=b.credential
        # Retain original grant/schema/ACL validation, strengthen all expiry checks.
        b.credential=lambda path,digest,deadline:credential(path,digest,max(deadline,time.time()+1260))
        return b
    m.bootstrap=bootstrap
    return m

def prepare():
    boundary();configured().bootstrap().protected_new(BASE)
    save(BASE/'PLAN.json',dict(source_sha256=ARCHIVE_SHA,science_plan_sha256=PLAN_SHA,source_binding_sha256=sha(SOURCE/'BINDING.json'),ref=REF,total_seconds=1200,setup_seconds=900,replay_seconds=180,closeout_seconds=120,enable_gpu=False,enable_tpu=False,automatic_replay=False,authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'))
    return dict(status='PREPARED_NO_PROVIDER_CALL',base=str(BASE))

def access_binding(require_live=True):
    r=read(READBACK);intent=read(READBACK.parent/'INTENT.json');asset=r['files']['access.json']
    if r.get('version')!=1 or r.get('private') is not True or r.get('full_byte_readback_verified') is not True or set(r['files'])!={'access.json'}:raise ValueError('PRIVATE_FULL_ACCESS_READBACK_REQUIRED')
    if (intent['ref'],intent['version'],intent['private'],intent['sha256'],intent['bytes'],intent['expires_at_epoch'])!=(ACCESS,1,True,asset['sha256'],asset['bytes'],r['expires_at_epoch']):raise ValueError('ACCESS_INTENT_CHANGED')
    a=dict(ref=ACCESS+'/1',bytes=asset['bytes'],sha256=asset['sha256'],expires_at_epoch=r['expires_at_epoch'])
    if require_live:build.validate_access(a)
    return a

def render():
    boundary();access=access_binding();stage=BASE/'rendered';stage.mkdir(exist_ok=False)
    upload=stage/'input';upload.mkdir()
    binding=read(SOURCE/'BINDING.json');binding['access']=access
    shutil.copyfile(SOURCE/'source052.bin',upload/'source052.bin')
    # build.notebook hashes exactly json.dumps(indent=2) bytes, no newline conversion.
    with (upload/'BINDING.json').open('xb') as f:f.write(json.dumps(binding,indent=2).encode())
    save(stage/'act019_cloud026.ipynb',build.notebook(binding))
    save(upload/'dataset-metadata.json',dict(id=INPUT,title=INPUT.split('/')[1],licenses=[dict(name='other')],isPrivate=True))
    save(stage/'STAGING.json',dict(files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in upload.iterdir()},notebook_sha256=sha(stage/'act019_cloud026.ipynb')))
    check(require_live=True)
    return dict(status='RENDERED_NOT_PUBLISHED')

def check(*,require_live=False):
    boundary();p=read(BASE/'PLAN.json')
    if (p['source_sha256'],p['science_plan_sha256'],p['source_binding_sha256'])!=(ARCHIVE_SHA,PLAN_SHA,sha(SOURCE/'BINDING.json')):raise ValueError('PREPARATION_CHANGED')
    stage=BASE/'rendered';record=read(stage/'STAGING.json')
    if set(record['files'])!={'source052.bin','BINDING.json','dataset-metadata.json'} or {x.name for x in (stage/'input').iterdir()}!=set(record['files']):raise ValueError('STAGING_MEMBERS')
    for name,r in record['files'].items():
        f=stage/'input'/name
        if f.is_symlink() or f.stat().st_size!=r['bytes'] or sha(f)!=r['sha256']:raise ValueError('STAGING_BYTES')
    expected=read(SOURCE/'BINDING.json');expected['access']=access_binding(require_live)
    if read(stage/'input/BINDING.json')!=expected or read(stage/'act019_cloud026.ipynb')!=build.notebook(expected) or sha(stage/'act019_cloud026.ipynb')!=record['notebook_sha256']:raise ValueError('SOURCE_NOTEBOOK_BINDING')
    return record

def fields():
    check(require_live=True)
    return build.request(read(BASE/'rendered/act019_cloud026.ipynb'),access_binding())

def submit(api):
    from research.can_kaggle_20261026.dispatch032.provider_compat import absent,single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_objective017_deployment.request import sdk_request
    op=BASE/'submission'
    if op.exists():raise FileExistsError('Single save claimed; reconcile only')
    request=fields();record=check(require_live=True)
    files={k:v for k,v in record['files'].items() if k!='dataset-metadata.json'}
    if read(BASE/'source-publication/READBACK.json')!=dict(ref=INPUT+'/1',files=files,full_byte_readback_verified=True,private=True):raise ValueError('SOURCE_FULL_READBACK_REQUIRED')
    for ref in request['dataset_data_sources']:
        if metadata(api,ref[:-2])!=dict(private=True,version=1):raise ValueError('PRIVATE_V1_CHANGED')
    absent(api,'kernel',REF);fields();op.mkdir(exist_ok=False)
    save(op/'INTENT.json',dict(ref=REF,version=1,plan_sha256=sha(BASE/'PLAN.json'),notebook_sha256=record['notebook_sha256'],automatic_replay=False,total_seconds=1200,enable_gpu=False,enable_tpu=False,manual_url='https://www.kaggle.com/code/'+REF))
    save(op/'DISPATCH_CLOCK.json',dict(submitted_at_epoch=time.time(),total_seconds=1200))
    try:
        boundary()
        with api.build_kaggle_client() as client,single_save_transport(client),configured().bootstrap().quiet():response=client.kernels.kernels_api_client.save_kernel(sdk_request(request)).to_dict()
        save(op/'ACTUAL_SAVE_RESPONSE.json',response)
        validate_submission(response)
        return dict(status='SUBMITTED_NOT_ACCEPTED',ref=REF,kernel_id=response['kernelId'],version=1)
    except BaseException as e:save(op/'UNKNOWN.json',original.failure(e));raise

def validate_submission(s):
    if type(s['kernelId']) is not int or s['kernelId']<=0 or s['versionNumber']!=1 or s['ref'].removeprefix('/code/')!=REF:raise ValueError('EXACT_RETURNED_IDENTITY_REQUIRED')

def observer():
    s=read(BASE/'submission/ACTUAL_SAVE_RESPONSE.json');validate_submission(s)
    intent=read(BASE/'submission/INTENT.json')
    if sha(BASE/'PLAN.json')!=intent['plan_sha256'] or sha(BASE/'rendered/act019_cloud026.ipynb')!=intent['notebook_sha256']:raise ValueError('SUBMITTED_BYTES_CHANGED')
    m=adapter.configured(submission=s,notebook=read(BASE/'rendered/act019_cloud026.ipynb'))
    start=m.OUTPUT_CODE.index("file_pattern=r'");end=m.OUTPUT_CODE.index("')",start)
    m.OUTPUT_CODE=m.OUTPUT_CODE[:start]+"file_pattern=r'^contact052/(RESULT[.]json|SUPERVISOR[.]json|CONTACTS[.]jsonl|DEPLOY_RESULT[.]json)$'"+m.OUTPUT_CODE[end+1:]
    # Isolated reuse; old modules remain unchanged. Fail closed on upstream drift.
    body=inspect.getsource(m.observe)
    if body.count('2400')!=2 or body.count('time.time()+900')!=1:raise ValueError('OBSERVER_DEADLINE_ADAPTER_DRIFT')
    body=body.replace('2400','1200').replace('time.time()+900','time.time()+120')
    exec(compile(body,'contact053_bounded_observer','exec'),m.__dict__)
    return m

def classify_release(submission,source,status):
    validate_submission(submission)
    meta=source['metadata']
    if (meta['id'],meta['currentVersionNumber'],meta['ref'].removeprefix('/code/'),meta.get('isPrivate'))!=(submission['kernelId'],1,REF,True):raise ValueError('PROVIDER_IDENTITY_CHANGED')
    terminal=str(status.get('status','')).upper() in ('COMPLETE','ERROR','CANCELLED','CANCELED')
    return dict(status='EXACT_KERNEL_TERMINAL_CPU_SESSION_UNCONFIRMED' if terminal else 'RELEASE_UNCONFIRMED',kernel_id=submission['kernelId'],version=1,ref=REF,provider_status=status.get('status'),kernel_terminal_verified=terminal,cpu_session_release_verified=False,release_verified=False,session_evidence='No supported exact-session query in reused SDK path; do not substitute GPU quota',scientific_acceptance=False,automatic_replay=False)

def release(destination):
    m=observer();s=read(BASE/'submission/ACTUAL_SAVE_RESPONSE.json');dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    deadline=time.time()+120
    save(dest/'INTENT.json',dict(ref=REF,version=1,read_only=True,closeout_deadline_epoch=deadline))
    try:
        source=m.operation(m.SOURCE_CODE,[REF],deadline);status=m.operation(m.STATUS_CODE,[REF],deadline)
        after=m.operation(m.SOURCE_CODE,[REF],deadline)
        result=classify_release(s,source,status);classify_release(s,after,status)
        save(dest/'OBSERVATION.json',dict(metadata_before=source['metadata'],metadata_after=after['metadata'],provider=status,observed_at_epoch=time.time()))
    except Exception as e:result=dict(status='RELEASE_UNKNOWN',release_verified=False,error_type=type(e).__name__,automatic_replay=False)
    save(dest/'RESULT.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','access-create','access-readback','render','source-create','source-readback','submit','observe','release'])
    for name in ('access','staging','readback','temporary','destination'):p.add_argument('--'+name)
    a=p.parse_args()
    if a.command=='prepare':return prepare()
    if a.command=='render':return render()
    if a.command in ('observe','release'):
        if not a.destination:raise ValueError('Fresh explicit destination required')
        if a.command=='release':return release(a.destination)
        return observer().observe(BASE/'submission/ACTUAL_SAVE_RESPONSE.json',BASE/'submission/DISPATCH_CLOCK.json',a.destination)
    if os.name!='nt':raise ValueError('WINDOWS_PROTECTED_UPLOADER_REQUIRED')
    boundary();m=configured();b=m.bootstrap()
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    protect(BASE,verify=True)
    if a.command=='access-create':
        if not all((a.access,a.staging,a.readback,a.temporary)):raise ValueError('Protected explicit paths required')
        b.payload('private',a.access)
    from research.kaggle_adapter_20261024.account import authenticated_api
    with b.quiet():api=authenticated_api()
    if a.command=='access-create':return b.create_once(api,'private',a.staging,a.readback,a.temporary,a.access)
    if a.command=='access-readback':return b.readback(api,'private')
    return {'source-create':m.publish,'source-readback':m.source_readback,'submit':submit}[a.command](api)

if __name__=='__main__':
    try:print(json.dumps(main()))
    except Exception as e:print(json.dumps(original.failure(e)));raise SystemExit(1) from None
