"""Root-only039 commands. Import/prepare never acquire credentials or call providers."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import time
from research.act_continuation_20261027.execution036 import root as original
from research.act_continuation_20261027.execution036 import observe as source_observer
from . import build
from .entry import PLAN_SHA,REPORT

ROOT=original.ROOT
BASE=ROOT/'.runtime/act_feedback039'
SOURCE=build.OUT/'build003'
REF='lotus30/act-feedback-six-windows039'
INPUT='lotus30/act-feedback-source039'
ACCESS='lotus30/act-feedback-access039'
read,sha,save=original.read,original.sha,original.save

def boundary():
    if (ROOT/'STOP').exists() or (BASE/'STOP').exists():raise RuntimeError('STOP_REQUESTED')
    binding=read(SOURCE/'BINDING026.json')
    if sha(SOURCE/'source026.bin')!=binding['archive_sha256'] or sha(ROOT/REPORT/'PLAN.json')!=PLAN_SHA:raise ValueError('SEALED_INPUT_CHANGED')

def configured():
    spec=importlib.util.spec_from_file_location('_act039_original_root',Path(original.__file__))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.BASE=BASE;m.SOURCE=SOURCE;m.KERNEL=REF;m.INPUT=INPUT;m.ACCESS=ACCESS
    m.READBACK=BASE/'bootstrap/private/READBACK.json';m.boundary=boundary
    m.ARCHIVE_SHA=read(SOURCE/'BINDING026.json')['archive_sha256']
    m.check=check
    return m

def prepare():
    boundary();m=configured();m.bootstrap().protected_new(BASE)
    save(BASE/'PLAN.json',dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        science_plan_sha256=PLAN_SHA,source_binding_sha256=sha(SOURCE/'BINDING026.json'),
        allocation='NEW_FEEDBACK038_DIAGNOSTIC_NOT_REPLAY_OR_RENEWAL',total_seconds=2400,
        setup_seconds=900,measurement_seconds=900,closeout_seconds=600,max_save_attempts=1,
        max_controls=1080,max_forwards=1080,per_case_max_controls=180,automatic_replay=False,
        original036_and037_unchanged=True,ref=REF))
    return dict(status='PROTECTED_PREPARATION_NO_PROVIDER_CALL',base=str(BASE))

def check(*,require_live=False):
    boundary();plan=read(BASE/'PLAN.json')
    if plan['science_plan_sha256']!=PLAN_SHA or plan['source_binding_sha256']!=sha(SOURCE/'BINDING026.json'):raise ValueError('PREPARED_SOURCE_CHANGED')
    stage=BASE/'rendered';record=read(stage/'STAGING.json')
    if {p.name for p in (stage/'input').iterdir()}!=set(record['files']):raise ValueError('STAGING_MEMBERS')
    for name,row in record['files'].items():
        p=stage/'input'/name
        if p.is_symlink() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('STAGING_BYTES')
    if sha(stage/'act019_cloud026.ipynb')!=record['notebook_sha256']:raise ValueError('NOTEBOOK_BYTES')
    binding=read(stage/'input/BINDING026.json');m=configured()
    original_binding=read(SOURCE/'BINDING026.json')
    if {k:v for k,v in binding.items() if k!='short_bootstrap'}!=original_binding:raise ValueError('SOURCE_BINDING')
    if binding['short_bootstrap']['readback_receipt_sha256']!=sha(m.READBACK):raise ValueError('ACCESS_BINDING')
    if require_live and binding['short_bootstrap']['expires_at_epoch']<=time.time()+960:raise TimeoutError('BOOTSTRAP_EXPIRED')
    return record

def render():
    boundary();m=configured();receipt=read(m.READBACK);intent=read(m.READBACK.parent/'INTENT.json')
    asset=receipt['files']['access.json'];expiry=receipt['expires_at_epoch']
    if (receipt.get('version')!=1 or receipt.get('private') is not True or receipt.get('full_byte_readback_verified') is not True
        or set(receipt['files'])!={'access.json'} or intent.get('ref')!=ACCESS or intent.get('version')!=1 or intent.get('private') is not True
        or intent.get('sha256')!=asset['sha256'] or intent.get('bytes')!=asset['bytes'] or intent.get('expires_at_epoch')!=expiry
        or expiry<=time.time()+960):raise ValueError('LIVE_ORIGINAL_PRIVATE_READBACK')
    binding=read(SOURCE/'BINDING026.json');binding['short_bootstrap']=dict(dataset_ref=ACCESS+'/1',mount_path='/kaggle/input/datasets/'+ACCESS+'/access.json',sha256=asset['sha256'],bytes=asset['bytes'],expires_at_epoch=expiry,readback_receipt_sha256=sha(m.READBACK))
    stage=BASE/'rendered';stage.mkdir();upload=stage/'input';upload.mkdir()
    shutil.copyfile(SOURCE/'source026.bin',upload/'source026.bin');save(upload/'BINDING026.json',binding)
    code=build.code(sha(upload/'BINDING026.json'))
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),language_info=dict(name='python')),
        cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
    save(stage/'act019_cloud026.ipynb',notebook)
    save(upload/'dataset-metadata.json',dict(id=INPUT,title=INPUT.split('/')[1],licenses=[dict(name='other')],isPrivate=True))
    save(stage/'STAGING.json',dict(files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in upload.iterdir()},notebook_sha256=sha(stage/'act019_cloud026.ipynb')))
    check(require_live=True);return dict(status='RENDERED_NOT_SUBMITTED')

def fields():
    check(require_live=True)
    return dict(slug=REF,new_title=REF.split('/')[1],text=(BASE/'rendered/act019_cloud026.ipynb').read_text(encoding='utf8'),language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
        dataset_data_sources=[INPUT+'/1',ACCESS+'/1',original.ENVIRONMENT]+read(SOURCE/'BINDING026.json')['additional_datasets'],session_timeout_seconds=2400,machine_shape='NvidiaTeslaT4')

def submit(api):
    from research.can_kaggle_20261026.dispatch032.provider_compat import absent,single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_objective017_deployment.request import sdk_request
    from research.kaggle_adapter_20261024.resource_policy import build_policy,validate_policy
    op=BASE/'submission'
    if op.exists():raise FileExistsError('Original save attempt exists; reconcile only')
    request=fields();m=configured();record=check(require_live=True)
    files={k:v for k,v in record['files'].items() if k!='dataset-metadata.json'}
    if read(BASE/'source-publication/READBACK.json')!=dict(ref=INPUT+'/1',files=files,full_byte_readback_verified=True,private=True):raise ValueError('SOURCE_FULL_READBACK_REQUIRED')
    for ref in request['dataset_data_sources']:
        if metadata(api,ref[:-2])!=dict(private=True,version=1):raise ValueError('PRIVATE_V1_CHANGED')
    policy=build_policy(REF.split('/')[1],purpose='Frozen038 six real observation windows with non-applied fresh probes',lease_seconds=2400,shutdown_reserve_seconds=600,max_total_wall_seconds=2400)
    if validate_policy(policy):raise ValueError('FINITE_POLICY')
    with api.build_kaggle_client() as client:q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    times=[getattr(q,k).total_seconds() for k in ('total_time_allowed','time_used','time_reserved')]
    if any(not math.isfinite(x) or x<0 for x in times) or times[0]-times[1]-times[2]<2400:raise ValueError('EXISTING_QUOTA_INSUFFICIENT')
    absent(api,'kernel',REF);fields();op.mkdir()
    save(op/'INTENT.json',dict(ref=REF,version=1,plan_sha256=sha(BASE/'PLAN.json'),notebook_sha256=record['notebook_sha256'],automatic_replay=False,policy=policy,account_quota_before_seconds=times,manual_url='https://www.kaggle.com/code/'+REF,cancellation='Finite CLI; exact kernel URL manual cancellation, no immediate remote STOP claim'))
    save(op/'DISPATCH_CLOCK.json',dict(submitted_at_epoch=time.time(),total_seconds=2400))
    try:
        with api.build_kaggle_client() as client,single_save_transport(client),m.bootstrap().quiet():response=client.kernels.kernels_api_client.save_kernel(sdk_request(request)).to_dict()
        save(op/'ACTUAL_SAVE_RESPONSE.json',response)
        if response['versionNumber']!=1 or not response['kernelId'] or response['ref'].removeprefix('/code/')!=REF:raise ValueError('ACTUAL_ID_RECONCILIATION_REQUIRED')
        return dict(status='SUBMITTED_NOT_ACCEPTED',ref=REF,kernel_id=response['kernelId'],version=1)
    except BaseException as e:save(op/'UNKNOWN.json',original.failure(e));raise

def observer():
    op=BASE/'submission';submission=read(op/'ACTUAL_SAVE_RESPONSE.json');intent=read(op/'INTENT.json')
    if sha(BASE/'PLAN.json')!=intent['plan_sha256'] or sha(BASE/'rendered/act019_cloud026.ipynb')!=intent['notebook_sha256']:raise ValueError('SUBMITTED_BYTES_CHANGED')
    if type(submission['kernelId']) is not int or submission['kernelId']<=0 or submission['versionNumber']!=1 or submission['ref'].removeprefix('/code/')!=REF:raise ValueError('ACTUAL_IDENTITY')
    m=source_observer.configured(submission=submission,notebook=read(BASE/'rendered/act019_cloud026.ipynb'))
    start=m.OUTPUT_CODE.index("file_pattern=r'");end=m.OUTPUT_CODE.index("')",start)
    m.OUTPUT_CODE=m.OUTPUT_CODE[:start]+"file_pattern=r'^act_feedback039/(MEASUREMENT[.]tar|ARCHIVE[.]json|CLOCK[.]json|ENVIRONMENT[.]json|FAILURE[.]json|SETUP_FAILURE[.]json|RESTORE_FAILURE[.]json|CLOSEOUT_FAILURE[.]json|NOTEBOOK_TERMINAL[.]json)$'"+m.OUTPUT_CODE[end+1:]
    compile(m.OUTPUT_CODE,'observer039','exec');return m

def release(destination):
    spec=importlib.util.spec_from_file_location('research.b1_objective017_deployment._release039',ROOT/'research/b1_objective017_deployment/release.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.KERNEL=REF
    m.operation=observer().operation
    return m.collect(BASE/'submission/ACTUAL_SAVE_RESPONSE.json',destination)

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
    boundary();m=configured();bootstrap=m.bootstrap()
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    protect(BASE,verify=True)
    if a.command=='access-create':
        if not all((a.access,a.staging,a.readback,a.temporary)):raise ValueError('Protected explicit paths required')
        bootstrap.payload('private',a.access)
    from research.kaggle_adapter_20261024.account import authenticated_api
    with bootstrap.quiet():api=authenticated_api()
    if a.command=='access-create':return bootstrap.create_once(api,'private',a.staging,a.readback,a.temporary,a.access)
    if a.command=='access-readback':return bootstrap.readback(api,'private')
    return {'source-create':m.publish,'source-readback':m.source_readback,'submit':submit}[a.command](api)

if __name__=='__main__':
    try:print(json.dumps(main()))
    except Exception as e:print(json.dumps(original.failure(e)));raise SystemExit(1) from None
