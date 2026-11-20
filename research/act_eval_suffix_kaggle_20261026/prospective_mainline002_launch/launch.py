"""Root-only prepare -> private inputs/readback -> freeze -> single SDK save."""
import argparse,contextlib,io,json,math,os,shutil,tempfile,time,uuid,zipfile
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha
from research.act_eval_suffix_kaggle_20261026.prospective_mainline001 import prepare as old
from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.transport import metadata,indexed_files

ROOT=old.ROOT
RUNTIME='lotus30/act-exact-runtime-cpu001-input/1'
TRAINING='lotus30/doastra-original-cp313-environment-20261024-v2/1'
HERE=Path(__file__).parent
MODULE='research.act_eval_suffix_kaggle_20261026.prospective_mainline001.runtime'

def save(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def file_row(p):return dict(bytes=p.stat().st_size,sha256=sha(p))

def prepare(base,ref='lotus30/act-mainline-prospective002'):
    base=Path(base).resolve();base.relative_to(ROOT);base.mkdir(parents=True,exist_ok=False)
    nonce=str(uuid.uuid4());home='/tmp/act_mainline_launch_'+nonce.replace('-','');worker='/tmp/act_mainline_'+nonce.replace('-','')
    if sha(old.PACKET)!=old.PACKET_SHA or sha(old.COLD/'CONFIG.json')!=old.CONFIG_SHA:raise ValueError('Original cold identity differs')
    overlay=old.stage_overlay(base)
    bodies={p.relative_to(overlay).as_posix():dict(body=p.read_bytes().decode(),sha256=sha(p)) for p in overlay.rglob('*.py')}
    inp=base/'input';inp.mkdir();os.link(old.PACKET,inp/'SOURCE_PACKET.tar.bin');shutil.copyfile(HERE/'bootstrap.py',inp/'bootstrap.py')
    for folder,suffix in ((inp,'-input004'),):
        save(folder/'dataset-metadata.json',dict(id=ref+suffix,title=ref.split('/')[1]+suffix,licenses=[dict(name='other')]))
    runtime_receipt=ROOT/'.runtime/act_eval_suffix_kaggle_20261026/provider_cpu001/layout_revision001/READBACK.json'
    rt=read(runtime_receipt)
    if rt['status']!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or rt['ref']!=RUNTIME:raise ValueError('Original runtime readback missing')
    transport=read(ROOT/'.runtime/act_eval_suffix_kaggle_20261026/integration001/TRANSPORT_READY.json')
    wheels=[dict(filename=Path(v['path']).name,bytes=v['bytes'],sha256=v['sha256']) for v in transport['verified_wheels']]
    context=dict(task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024',endpoint=ref+'/version/1',notebook_uuid=nonce,source_packet_sha256=old.PACKET_SHA)
    cfg=dict(schema='act-mainline-prospective001.v1',context=context,source_packet_sha256=old.PACKET_SHA,
        config_sha256=old.CONFIG_SHA,cold=worker,worker_base=worker,qualification_queries=4,
        eligible_episodes=376,preserved_failures=7,preserved_unknown=1,prior_qualification_queries_lower_bound=8,
        old_attempt_remaining_queries=0,retry=False,wall_seconds=14390,provider_cap_seconds=14400,
        provider_cap_evidence=worker+'/PROVIDER_CAP_EVIDENCE.json',scope_path=worker+'/PROSPECTIVE_SCOPE.json',scope_sha256=sha(Path(old.__file__).with_name('SCOPE.json')))
    scope=Path(old.__file__).with_name('SCOPE.json')
    payload=dict(home=home,config=cfg,input_ref=ref+'-input004/1',grant_ref=ref+'-grant004/1',
        runtime_ref=RUNTIME,training_ref=TRAINING,runtime_files=rt['files'],requests_wheels=wheels,
        training_manifest_sha256=transport['original_training_manifest_sha256'],source_packet=file_row(old.PACKET),
        binary_sha256='a35753ccb97941cce1467786cce892e608141f09d717188a3235d4f51a754446',
        exact_python='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]',overlay=bodies,
        scope_raw=scope.read_bytes().decode(),bootstrap_sha256=sha(HERE/'bootstrap.py'))
    save(base/'PAYLOAD_DRAFT.json',payload)
    save(base/'PLAN.json',dict(schema='act-mainline-launch002.plan.v1',ref=ref,nonce=nonce,
        provider_cap_seconds=14400,worker_wall_seconds=14390,provider_verified=False,allocated=False,
        automatic_replay=False,inputs=[RUNTIME,TRAINING,payload['input_ref'],payload['grant_ref']],
        draft_sha256=sha(base/'PAYLOAD_DRAFT.json'),module_sha256=sha(__file__),bootstrap_sha256=sha(HERE/'bootstrap.py'),
        input_files={p.name:file_row(p) for p in inp.iterdir() if p.name!='dataset-metadata.json'}))
    return dict(status='PREPARED_UNALLOCATED_PROVIDER_UNVERIFIED',base=str(base),nonce=nonce)

def check(base):
    p=read(base/'PLAN.json')
    if (p['draft_sha256']!=sha(base/'PAYLOAD_DRAFT.json') or p['module_sha256']!=sha(__file__)
        or p['bootstrap_sha256']!=sha(HERE/'bootstrap.py') or p['provider_verified'] is not False):raise ValueError('Prepared identity differs')
    for name,row in p['input_files'].items():
        if file_row(base/'input'/name)!=row:raise ValueError('Input changed')
    return p

def require_private_ignores(base,text=None):
    lines=set((ROOT/'.gitignore').read_text().splitlines() if text is None else text.splitlines())
    required={'/'+(base/part).relative_to(ROOT).as_posix()+'/' for part in ('grant','grant_publish')}
    if not required<=lines:raise ValueError('Root must add exact grant/grant_publish ignore rules before secret staging')

def grant_folder(base):return base/'grant/upload'

def role_ref(base,role):return read(base/'PAYLOAD_DRAFT.json')[role+'_ref'].rsplit('/',1)[0]

def stage_grant(base,grant):
    p=check(base);folder=base/'grant'
    if folder.exists():raise FileExistsError('Grant already staged; no replacement within nonce')
    require_private_ignores(base)
    raw=Path(grant).read_bytes();v=json.loads(raw)
    if set(v)!={'access_token','expires_at_epoch','scopes'} or not isinstance(v['access_token'],str) or v['expires_at_epoch']<=time.time()+2700:
        raise ValueError('Only fresh short projection with2700s upload reserve')
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    folder.mkdir(mode=0o700);protect(folder)
    upload=grant_folder(base);upload.mkdir(mode=0o700)
    fd=os.open(upload/'access.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as out:out.write(raw)
    ref=role_ref(base,'grant');save(upload/'dataset-metadata.json',dict(id=ref,title=ref.split('/')[1],licenses=[dict(name='other')]))
    protect(folder,verify=True)
    save(base/'GRANT_IDENTITY.json',dict(file=file_row(upload/'access.json'),expires_at_epoch=v['expires_at_epoch']))

def publish_one(base,role,api):
    p=check(base);folder=grant_folder(base) if role=='grant' else base/role;ref=role_ref(base,role);op=base/(role+'_publish')
    if op.exists():return dict(status='EXISTING_INTENT_RECONCILE_ONLY',role=role)
    if role=='grant' and not (base/'GRANT_IDENTITY.json').exists():raise ValueError('Root short grant required')
    if role=='grant':require_private_ignores(base)
    op.mkdir(mode=0o700)
    if role=='grant':
        from scripts.colab_maintenance_20261021.runtime.capture import protect
        protect(base/'grant',verify=True);protect(op)
        if {p.name for p in folder.iterdir()}!={'access.json','dataset-metadata.json'}:raise ValueError('Grant upload allowlist differs')
    save(op/'INTENT.json',dict(ref=ref,private=True,version=1,automatic_replay=False,
        files={x.name:file_row(x) for x in folder.iterdir() if x.name!='dataset-metadata.json'}))
    original=api.with_retry
    def once(func,*args,**kwargs):
        return original(func,max_retries=1) if getattr(func,'__name__','')=='create_dataset' else original(func,*args,**kwargs)
    api.with_retry=once;prior_temp=tempfile.tempdir;(op/'temporary').mkdir(mode=0o700);tempfile.tempdir=str(op/'temporary')
    try:
        with contextlib.redirect_stdout(io.StringIO()):raw=api.dataset_create_new(str(folder),public=False,quiet=True,convert_to_csv=False,dir_mode='skip').to_dict()
        save(op/'RESPONSE.json',raw)
    except BaseException as e:
        save(op/'ERROR.json',dict(status='UNKNOWN_NO_REPLAY',error_type=type(e).__name__));raise
    finally:api.with_retry=original;tempfile.tempdir=prior_temp
    return dict(status='CREATE_RETURNED_READBACK_REQUIRED',role=role)

def reconcile_one(base,role,api):
    check(base);op=base/(role+'_publish');intent=read(op/'INTENT.json');ref=intent['ref']
    if role=='grant':
        require_private_ignores(base)
        from scripts.colab_maintenance_20261021.runtime.capture import protect
        protect(op,verify=True)
    if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Private exact v1 required')
    if indexed_files(api,ref+'/1')!={k:v['bytes'] for k,v in intent['files'].items()}:return dict(status='INDEX_PENDING')
    out=op/'readback';out.mkdir(exist_ok=True)
    for name,row in intent['files'].items():
        target=out/name
        if not target.exists():
            attempt=out/uuid.uuid4().hex;attempt.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):api.dataset_download_file(ref+'/1',name,path=str(attempt),quiet=True,force=False,unzip=False)
            source=attempt/name
            if not source.exists():
                with zipfile.ZipFile(attempt/(name+'.zip')) as z:
                    if z.namelist()!=[name] or z.getinfo(name).file_size!=row['bytes']:raise ValueError('Download envelope differs')
                    with z.open(name) as src,source.open('xb') as dst:shutil.copyfileobj(src,dst)
            if file_row(source)!=row:raise ValueError('Readback bytes differ')
            os.link(source,target)
        if file_row(target)!=row:raise ValueError('Retained readback differs')
    if role=='grant':protect(op,verify=True)
    if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Dataset changed')
    result=dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=ref+'/1',files=intent['files'])
    if not (op/'READBACK.json').exists():save(op/'READBACK.json',result)
    elif read(op/'READBACK.json')!=result:raise ValueError('Readback receipt changed')
    return result

def quota(api,target):
    # This SDK supplies weekly time quota, not an atomic concurrent-slot promise.
    with api.build_kaggle_client() as client:q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    seconds={k:getattr(q,k).total_seconds() for k in ('time_used','time_reserved','total_time_allowed')}
    if any(not math.isfinite(x) or x<0 for x in seconds.values()) or seconds['total_time_allowed']-seconds['time_used']-seconds['time_reserved']<14400:raise ValueError('Actual remaining GPU quota below14400s')
    result=dict(status='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',provider_verified=False,
        time_quota_verified=True,provider_admission='PROVIDER_ADMISSION_PENDING',concurrent_slot='UNKNOWN_PROVIDER_DECIDES',observed_epoch=time.time(),
        chosen_cap_seconds=14400,quota_seconds=seconds,allocated=False,automatic_replay=False)
    save(target,result);return result

def freeze(base,quota_receipt):
    p=check(base);q=read(quota_receipt)
    if (q.get('status')!='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING' or q.get('time_quota_verified') is not True
        or q.get('provider_verified') is not False or q.get('provider_admission')!='PROVIDER_ADMISSION_PENDING'
        or q.get('chosen_cap_seconds')!=14400 or time.time()-q['observed_epoch']>300):raise ValueError('Actual fresh time quota required; admission stays pending')
    seconds=q['quota_seconds']
    if any(not math.isfinite(v) or v<0 for v in seconds.values()) or seconds['total_time_allowed']-seconds['time_used']-seconds['time_reserved']<14400:raise ValueError('Insufficient actual time quota')
    for role in ('input','grant'):
        receipt=read(base/(role+'_publish')/'READBACK.json')
        if receipt['status']!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or receipt['ref']!=role_ref(base,role)+'/1':raise ValueError('Original private input readback required')
        folder=grant_folder(base) if role=='grant' else base/role
        expected={x.name:file_row(x) for x in folder.iterdir() if x.name!='dataset-metadata.json'}
        if receipt['files']!=expected:raise ValueError('Readback does not bind staged bytes')
        for name,row in expected.items():
            if file_row(base/(role+'_publish')/'readback'/name)!=row:raise ValueError('Original full-byte readback missing')
    grant=read(base/'GRANT_IDENTITY.json')
    if grant['expires_at_epoch']<=time.time()+2400:raise ValueError('Grant consumed by preparation; no submit')
    payload=read(base/'PAYLOAD_DRAFT.json');payload['grant']=grant['file'];payload['cap_raw']=Path(quota_receipt).read_bytes().decode()
    payload['config']['provider_cap_evidence_sha256']=sha(quota_receipt)
    code='import time,json,hashlib\nfrom pathlib import Path\nstarted=time.monotonic()\npayload='+repr(payload)+'\n'
    code+='source=Path("/kaggle/input/datasets")/payload["input_ref"].rsplit("/",1)[0]/"bootstrap.py"\n'
    code+='assert hashlib.sha256(source.read_bytes()).hexdigest()==payload["bootstrap_sha256"]\nns={"__name__":"act_mainline002_bootstrap"}\nexec(compile(source.read_bytes(),str(source),"exec"),ns)\nns["entry"](payload,started)\n'
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),language_info=dict(name='python',version='3.13.16')),
        cells=[dict(id='mainline-'+p['nonce'].replace('-','')[:12],cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))])
    save(base/'notebook.ipynb',notebook)
    save(base/'CAP_EVIDENCE.json',q)
    host=dict(payload['config'],cold=str(old.COLD),provider_cap_evidence=str(Path(quota_receipt).resolve()),scope_path=str(Path(old.__file__).with_name('SCOPE.json')))
    save(base/'HOST_CONFIG.json',host)
    frozen=dict(ref=p['ref'],notebook_sha256=sha(base/'notebook.ipynb'),quota_sha256=sha(quota_receipt),quota_path=str(Path(quota_receipt).resolve()),inputs=p['inputs'],
        plan_sha256=sha(base/'PLAN.json'),host_config_sha256=sha(base/'HOST_CONFIG.json'),private=True,gpu=True,internet=True,cap=14400,retry=False,
        provider_admission='PROVIDER_ADMISSION_PENDING',allocated=False)
    save(base/'FROZEN.json',frozen);return dict(status='FROZEN_NOT_SUBMITTED',ref=p['ref'])

def request(base):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    f=read(base/'FROZEN.json');check(base)
    if sha(base/'notebook.ipynb')!=f['notebook_sha256'] or sha(base/'PLAN.json')!=f['plan_sha256']:raise ValueError('Frozen identity drift')
    req=ApiSaveKernelRequest();req.slug=f['ref'];req.new_title=f['ref'].split('/')[1]
    req.text=(base/'notebook.ipynb').read_bytes().decode();req.language='python';req.kernel_type='notebook';req.is_private=True
    req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=True;req.machine_shape='NvidiaTeslaT4'
    req.session_timeout_seconds=14400;req.dataset_data_sources=f['inputs'];req.kernel_data_sources=[];req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return req

def submit(base,api):
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    req=request(base);f=read(base/'FROZEN.json');q=read(f['quota_path'])
    if sha(f['quota_path'])!=f['quota_sha256'] or time.time()-q['observed_epoch']>300:raise ValueError('Quota snapshot stale or changed')
    if read(base/'GRANT_IDENTITY.json')['expires_at_epoch']<=time.time()+2400:raise ValueError('Short grant stale before submit')
    for ref in f['inputs']:
        if metadata(api,ref.rsplit('/',1)[0])!=dict(private=True,version=1):raise ValueError('Private input identity changed')
    payload=read(base/'PAYLOAD_DRAFT.json')
    if indexed_files(api,RUNTIME)!={k:v['bytes'] for k,v in payload['runtime_files'].items()}:raise ValueError('Original exact runtime index changed')
    training=indexed_files(api,TRAINING)
    if not {'manifest.json','linux_requirements.lock'}<=set(training) or any(training.get('wheels/'+r['filename'])!=r['bytes'] for r in payload['requests_wheels']):raise ValueError('Original environment input index changed')
    token=None
    for _ in range(12):
        response=api.kernels_list_with_response(mine=True,user='lotus30',page_size=100,page_token=token)
        if response is None:raise ValueError('Own inventory unavailable')
        if any(x.ref.removeprefix('/code/')==f['ref'] for x in response.kernels or []):raise ValueError('Existing target; no resubmit')
        token=response.next_page_token
        if not token:break
    else:raise ValueError('Own inventory incomplete')
    if time.time()-q['observed_epoch']>300:raise ValueError('Quota snapshot expired during read-only preflight')
    op=base/'save';op.mkdir(exist_ok=False);save(op/'INTENT.json',dict(frozen_sha256=sha(base/'FROZEN.json'),ref=f['ref'],automatic_replay=False,
        provider_admission='PROVIDER_ADMISSION_PENDING',allocated=False))
    save(op/'REQUEST.json',req.to_dict())
    try:
        with api.build_kaggle_client() as client,single_save_transport(client):raw=client.kernels.kernels_api_client.save_kernel(req).to_dict()
        save(op/'RESPONSE.json',raw)
    except BaseException as e:save(op/'ERROR.json',dict(status='UNKNOWN_NO_REPLAY',error_type=type(e).__name__));raise
    if type(raw.get('kernelId')) is not int or raw.get('versionNumber')!=1 or raw.get('ref','').removeprefix('/code/')!=f['ref']:raise ValueError('Actual save identity unexpected; reconcile only')
    save(op/'SUBMISSION.json',dict(kernel_id=raw['kernelId'],version=1,ref=f['ref']));return dict(status='SAVE_RETURNED_ALLOCATION_NOT_INFERRED',ref=f['ref'],provider_admission='AWAIT_ORIGINAL_SESSION_STATUS')

def observe(base,api):
    from research.b1_remaining_kaggle_20261025.session_termination_probe import sdk_snapshot
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    submission=read(base/'save/SUBMISSION.json');f=read(base/'FROZEN.json');view=sdk_snapshot(api,submission)
    for side in ('before','after'):
        m=view[side]['metadata']
        if (m['id']!=submission['kernel_id'] or m['currentVersionNumber']!=1 or m['ref'].removeprefix('/code/')!=f['ref']
            or m.get('isPrivate') is not True or m.get('enableGpu') is not True or m.get('enableInternet') is not True
            or code_identity(json.loads(view[side]['blob']['source']))!=code_identity(read(base/'notebook.ipynb'))):raise ValueError('Actual source/identity differs')
    out=base/('observation_'+uuid.uuid4().hex);out.mkdir();save(out/'SNAPSHOT.private.json',view)
    result=dict(status=view['status']['status'],source_verified=True,submission=submission,scientific_acceptance=False)
    save(out/'RESULT.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','grant','publishrefs','reconcile','quota','freeze','save','observe']);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--ref',default='lotus30/act-mainline-prospective002');p.add_argument('--grant');p.add_argument('--quota-receipt',type=Path)
    a=p.parse_args();b=a.base.resolve()
    if a.command=='prepare':result=prepare(b,a.ref)
    elif a.command=='grant':stage_grant(b,a.grant);result={'status':'PRIVATE_SHORT_GRANT_STAGED'}
    elif a.command=='freeze':result=freeze(b,a.quota_receipt)
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api=authenticated_api()
        if a.command=='publishrefs':result=[publish_one(b,r,api) for r in ('input','grant')]
        elif a.command=='reconcile':result=[reconcile_one(b,r,api) for r in ('input','grant')]
        elif a.command=='quota':result=quota(api,a.quota_receipt)
        elif a.command=='observe':result=observe(b,api)
        else:result=submit(b,api)
    print(json.dumps(result))
