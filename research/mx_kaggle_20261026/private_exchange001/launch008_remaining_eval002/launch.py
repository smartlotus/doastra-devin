"""Prospective queue allowance; original runtime/science and single-save remain unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).parent
ORIGINAL=HERE/"source"


def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2);f.write('\n')


def no_credentials(value):
    if isinstance(value,dict):
        if any(k.lower() in {'access_token','refresh_token','client_secret','authorization','id_token'} for k in value):
            raise ValueError('Credential body forbidden in notebook configuration')
        for item in value.values():no_credentials(item)
    elif isinstance(value,list):
        for item in value:no_credentials(item)


def catalog():
    prior=read(ROOT/'reports/mx_kaggle_20261025/MOUNT_REUSE_001.json')
    data=read(ROOT/'reports/mx_kaggle_20261025/DATA_TRANSFER_001_VALIDATION.json')['receipt']
    python=read(ROOT/'reports/act_eval_resume_20261024/cpu_runtime001_evidence/INPUT_READBACK.json')
    if not data['private'] or python['status']!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED':raise ValueError('Original index evidence required')
    def mount(ref):return '/kaggle/input/datasets/'+ref.removesuffix('/1')
    train=prior['training']['dataset'];model=prior['model']['dataset'];native=prior['native']['dataset']
    return dict(dataset_refs=[train,model,native,data['dataset_ref'],python['ref']],python_files=python['files'],
        python_mount=mount(python['ref']),mounts=dict(training_tree=mount(train),
        native_archive=mount(native)+'/native.tar.bin',data_archive=mount(data['dataset_ref'])+'/dataset.tar.bin',
        descriptor=mount(data['dataset_ref'])+'/descriptor.json',
        checkpoint=mount(model)+'/inputs/model/g_005000_ec3a114e548d4c44b53844b2cd0af732.pt',
        backbone=mount(model)+'/inputs/model/resnet18-f37072fd.pth'))


def entry_window(cfg, now):
    """Queue is bounded independently; each admitted runtime still gets at most4800s."""
    if cfg['total_seconds'] != 4800 or cfg['dispatch_deadline_epoch'] != cfg['frozen_epoch'] + 900:
        raise ValueError('Exact queue/runtime bounds required')
    if cfg['not_after_epoch'] != cfg['dispatch_deadline_epoch'] + 4800:
        raise ValueError('Exact root host upper bound required')
    if now < cfg['frozen_epoch'] or now > cfg['dispatch_deadline_epoch']:
        raise TimeoutError('Finite dispatch window exceeded; no worker')
    return dict(cfg, not_after_epoch=min(cfg['not_after_epoch'], now + 4800))


def submit_window(cfg, now):
    if not 0 <= now - cfg['frozen_epoch'] <= 60:
        raise TimeoutError('Freeze too old; no submit')
    quota = cfg['quota_receipt']
    if (quota['kernel_ref'] != cfg['kernel_ref'] or quota.get('time_quota_verified') is not True
        or not 0 <= now-quota['observed_epoch'] <= 300 or quota['available_gpu_seconds'] < 4800):
        raise ValueError('Fresh actual root quota observation required')


def notebook(cfg):
    no_credentials(cfg)
    body='import hashlib,json,time,signal\nfrom pathlib import Path\n'
    body+='cfg=json.loads('+repr(json.dumps(cfg))+')\n'
    import inspect
    body+=inspect.getsource(entry_window)+'\n'
    body+='cfg=entry_window(cfg,time.time())\n'
    body+='def expired(*args): raise TimeoutError("Frozen MX job deadline")\n'
    body+='signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,cfg["not_after_epoch"]-time.time()))\n'
    body+='p=Path(cfg["job_path"]);raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==cfg["job_sha256"]\n'
    body+='scope={"__name__":"mx_launch004","__file__":str(p)};exec(compile(raw,str(p),"exec"),scope)\n'
    body+='result={"status":"FAILED_NO_REPLAY"}\ntry:\n value=scope["bootstrap"](cfg)\n result={"status":value["status"],"terminal_provider_commit":value.get("terminal_provider_commit",False)}\n'
    body+='except BaseException as exc:\n result["error_type"]=type(exc).__name__\n'
    body+='finally:\n Path("/kaggle/working/MX_LAUNCH004.json").write_text(json.dumps(result))\n'
    body+='if result["status"]=="FAILED_NO_REPLAY": raise RuntimeError("MX failed; sanitized receipt retained") from None\n'
    compile(body,'MX_LAUNCH004','exec')
    return dict(cells=[dict(id='mx-launch006-queue-compat',cell_type='code',execution_count=None,metadata={},outputs=[],source=body.splitlines(True))],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.13')),nbformat=4,nbformat_minor=5)


def freeze(settings,expected,destination):
    if sha(settings)!=expected:raise ValueError('Root-frozen launch settings required')
    cfg=read(settings);no_credentials(cfg);assets=catalog()
    if (cfg['total_seconds']!=4800 or cfg.get('provider_admission')!='PROVIDER_ADMISSION_PENDING'
        or cfg.get('provider_allocated') is not False or not cfg['kernel_ref'].startswith('lotus30/')
        or not cfg['nonce']):raise ValueError('Finite request with provider admission pending required')
    private=cfg['private_input_receipt']
    if (private['private'] is not True or private['version']!=1 or private['full_byte_readback_verified'] is not True
        or private['sha256']!=cfg['bootstrap_sha256']):raise ValueError('Root verified private bootstrap input required')
    if private['expires_at_epoch']<time.time()+2520:raise ValueError('Bootstrap setup lifetime insufficient')
    if cfg['bootstrap_path']!='/kaggle/input/datasets/'+private['ref']+'/access.json':raise ValueError('Exact private bootstrap path required')
    source=cfg['source_input_receipt']
    if source['private'] is not True or source['version']!=1 or source['full_byte_readback_verified'] is not True:
        raise ValueError('Root verified private source input required')
    names={'continuation002.py': '3937dd62b8f3741bc8a49f1fbac1b12874d9ed7ec681776e47ac45c82bfc6c9e', 'continuation_remaining.py': '01ca793e5de43f3e498268e2dbd1f4294ecb449377c9923c78b94fa2365a48f2', 'job.py': '3be024a6f74e9d0e99315fec369be99b7110a43a4abb86cf53b2447dad101e2c', 'packet010.tar.bin': '3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9', 'recovery_metadata.tar.bin': 'd33a1920d9628ff98110bf7098c1168da1b587f6f8f3907d714f5ed44de47322', 'remaining.py': 'de7d2f17157ef9e772f6703ff77efc55ec157c9f0ca290155d9aedb6ae9acefd', 'runtime.py': 'd23e300cae055403019bee6d0b32f0408eec9d48d498c2f1f335602e6996264f'}
    if set(source['files'])!=set(names) or any(source['files'][n]['sha256']!=h for n,h in names.items()):
        raise ValueError('Exact prospective remaining-evaluation source required')
    frozen_epoch=time.time()
    base='/kaggle/input/datasets/'+source['ref']
    cfg.update(assets,packet_archive=base+'/packet010.tar.bin',continuation_entry=base+'/continuation002.py',
        revision_entry=base+'/continuation_remaining.py',job_path=base+'/job.py',job_sha256=names['job.py'],
        bootstrap_expires_at_epoch=private['expires_at_epoch'],frozen_epoch=frozen_epoch,dispatch_deadline_epoch=frozen_epoch+900,not_after_epoch=frozen_epoch+900+4800)
    cfg['dataset_refs'] += [source['ref']+'/1',private['ref']+'/1']
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    write(out/'CONFIG.json',cfg);write(out/'notebook.ipynb',notebook(cfg))
    record=dict(config_sha256=sha(out/'CONFIG.json'),notebook_sha256=sha(out/'notebook.ipynb'),
        launch_sha256=sha(__file__),job_sha256=sha(ORIGINAL/'job.py'),kernel_ref=cfg['kernel_ref'],
        dataset_refs=cfg['dataset_refs'],seconds=4800,automatic_replay=False,provider_calls=0)
    write(out/'FROZEN.json',record);return record


def submit(base,api):
    """Root invokes once after permission restored. No uploads or credential export."""
    from research.b1_remaining_kaggle_20261025 import provider_lifecycle as life
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    base=Path(base);f=read(base/'FROZEN.json');cfg=read(base/'CONFIG.json')
    if sha(base/'CONFIG.json')!=f['config_sha256'] or sha(base/'notebook.ipynb')!=f['notebook_sha256'] or sha(__file__)!=f['launch_sha256']:
        raise ValueError('Frozen launch changed')
    submit_window(cfg,time.time())
    for ref in cfg['dataset_refs']:
        if metadata(api,ref.removesuffix('/1'))!=dict(private=True,version=1):raise ValueError('Input privacy/version changed')
    token=None
    for unused in range(12):
        response=api.kernels_list_with_response(mine=True,page_token=token,page_size=100)
        if any(row.ref.removeprefix('/code/')==cfg['kernel_ref'] for row in response.kernels or []):
            raise ValueError('Existing exact ref; no replay or replacement')
        token=response.next_page_token
        if not token:break
    else:raise ValueError('Incomplete original provider inventory')
    request=ApiSaveKernelRequest();request.slug=cfg['kernel_ref'];request.new_title=cfg['kernel_ref'].split('/')[-1]
    request.text=(base/'notebook.ipynb').read_bytes().decode('utf-8');request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=cfg['dataset_refs'];request.kernel_data_sources=[]
    request.session_timeout_seconds=4800;request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    submit_window(cfg,time.time()) # Metadata/inventory time cannot extend freeze-to-save limit.
    operation=base/'lifecycle';life.create(operation,unit=cfg['nonce'],kernel_ref=cfg['kernel_ref'],
        notebook_sha256=f['notebook_sha256'],runtime_revision_sha256=f['job_sha256'],budget_seconds=4800,
        budget_snapshot_sha256=f['config_sha256'])
    write(operation/'REQUEST.json',request.to_dict())
    def send():
        submit_window(cfg,time.time()) # Final check immediately before the sole provider write.
        with api.build_kaggle_client() as client,single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(request).to_dict()
    return life.save_once(operation,send)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--sha256',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(freeze(a.settings,a.sha256,a.output)))
