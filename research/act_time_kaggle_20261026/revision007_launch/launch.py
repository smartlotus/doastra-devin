"""Root prepare/freeze and single original-provider submit; import is offline."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
from .catalog import ROOT,REPORT,build,read,sha

REF='lotus30/acttime-prospective006'
HERE=Path(__file__).parent
def indexed_complete(api,ref):
    # Bound package has six actual pages; original helper's five-page cap is insufficient.
    files={};token=None;seen=set()
    for unused in range(12):
        response=api.dataset_list_files(ref,page_token=token,page_size=100)
        if response.error_message:raise ValueError('Provider index error')
        for row in response.dataset_files:
            if row.name in files:raise ValueError('Duplicate indexed member')
            files[row.name]=row.total_bytes
        token=response.next_page_token
        if not token:return files
        if token in seen:raise ValueError('Repeated index cursor')
        seen.add(token)
    raise ValueError('Index bound exceeded')
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,ensure_ascii=False);f.write('\n')
def raw(path):return Path(path).read_bytes().decode('utf8')
def native_function():
    path=ROOT/'research/pusht_formal_eval_20261024/restore_environment.py'
    source=raw(path);tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_lock_without_fsspec')
    return ast.get_source_segment(source,node),sha(path)
def notebook(payload,bootstrap_source,total):
    if not 300<=total<=43200:raise ValueError('Finite total cap required')
    # Start before decoding payload/source. Parent signal bounds blocking provider I/O too.
    code='import time,signal\n_ACT_START=time.monotonic()\n_ACT_END=_ACT_START+'+repr(total)+'\n'
    code+='def _expired(*a): raise TimeoutError("Notebook total cap; no automatic replay")\n'
    code+='signal.signal(signal.SIGALRM,_expired);signal.setitimer(signal.ITIMER_REAL,max(.001,_ACT_END-time.monotonic()))\n'
    code+='import json\n_payload=json.loads('+repr(json.dumps(payload,ensure_ascii=False))+')\n'
    code+='_scope={"__name__":"acttime007_bootstrap"}\nexec('+repr(bootstrap_source)+',_scope)\n'
    code+='_error=None\ntry:\n _scope["run"](_payload,_ACT_END)\nexcept BaseException as _exc:\n _error=_exc\n raise RuntimeError("Bootstrap failed; see sanitized receipt") from None\nfinally:\n'
    code+=' from pathlib import Path\n _receipt=_scope["sanitized_receipt"](_ACT_END,_error)\n'
    code+=' with Path("/kaggle/working/ACTTIME_BOOTSTRAP007_RESULT.json").open("x",encoding="utf8") as _out: json.dump(_receipt,_out)\n'
    compile(code,'ACTTIME007_NOTEBOOK','exec')
    return dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
def receipt_private(path,config):
    value=read(path)
    ref=config['access_input'].removeprefix('/kaggle/input/datasets/').removesuffix('/access.json')
    if config['access_input']!='/kaggle/input/datasets/'+ref+'/access.json' or not ref.startswith('lotus30/'):
        raise ValueError('Exact root private input mount required')
    row=value['datasets'][ref]
    if (row.get('private') is not True or row.get('version')!=1 or row.get('full_byte_readback_verified') is not True
        or set(row.get('files',{}))!={'access.json'} or row['files']['access.json']['sha256']!=config['bootstrap_sha256']):
        raise ValueError('Actual private version1 full-byte receipt required')
    if row.get('expires_at_epoch',0)<=time.time()+1200:raise ValueError('Fresh bootstrap reserve insufficient')
    return ref,row
def freeze(packet,destination,private_receipt,cap):
    from research.act_time_kaggle_20261026.revision006.worker import validate
    packet=Path(packet);destination=Path(destination).resolve()
    destination.relative_to(ROOT/'reports/act_time_kaggle_20261026/revision007_launch')
    cfg=read(packet/'CONFIG.json');validate(cfg)
    overlay=read(packet/'SOURCE_OVERLAY.json');prepared=read(packet/'PREPARATION.json')
    if sha(packet/'CONFIG.json')!=prepared['config_sha256'] or sha(packet/'SOURCE_OVERLAY.json')!=prepared['overlay_sha256']:
        raise ValueError('006 prepared bytes changed')
    for name,digest in overlay['sha256'].items():
        if sha(ROOT/name)!=digest or hashlib.sha256(overlay['files'][name].encode()).hexdigest()!=digest:
            raise ValueError('006 source drift before freeze')
    ref,row=receipt_private(private_receipt,cfg);cap_value=read(cap)
    if (sha(cap)!=cfg['provider_cap_evidence']['sha256'] or cap_value.get('provider_verified') is not True
        or cap_value.get('kernel_ref')!=REF or cap_value.get('max_session_timeout_seconds',0)<cfg['wall_seconds']):
        raise ValueError('Root provider cap receipt differs')
    function,function_sha=native_function();assets=build()
    payload=dict(config=cfg,config_raw=raw(packet/'CONFIG.json'),cap_raw=raw(cap),assets=assets,
                 overlay=overlay,native_lock_function=function,native_restore_source_sha256=function_sha)
    destination.mkdir(parents=True,exist_ok=False)
    write(destination/'notebook.ipynb',notebook(payload,raw(HERE/'bootstrap.py'),min(cfg['wall_seconds'],cfg['prior_outer_cap_seconds'])))
    write(destination/'ASSETS.json',assets)
    write(destination/'PRIVATE_READBACK.json',read(private_receipt))
    result=dict(schema='acttime.launch007.frozen.v1',kernel_ref=REF,packet006=str(packet.resolve()),
        nonce=cfg['nonce'],notebook_sha256=sha(destination/'notebook.ipynb'),config_sha256=sha(packet/'CONFIG.json'),
        overlay_sha256=sha(packet/'SOURCE_OVERLAY.json'),private_receipt_sha256=sha(destination/'PRIVATE_READBACK.json'),
        cap_sha256=sha(cap),assets_sha256=sha(destination/'ASSETS.json'),
        sources={p.name:sha(p) for p in HERE.glob('*.py') if not p.name.startswith('test_')},
        dataset_refs=[r+'/1' for r in assets['refs']+[ref]],private_ref=ref,
        session_timeout_seconds=min(cfg['wall_seconds'],cfg['prior_outer_cap_seconds']),
        scientific_scope='One original prospective001 then unchanged36, same model/boot; no old qualification retry',
        old035_cap_scope='Closed instance only; original2100 preserved, not inherited by distinct prospective006',
        automatic_retry=False,provider_calls=0,science_calls=0)
    write(destination/'FROZEN.json',result);return result
def check(base):
    base=Path(base);f=read(base/'FROZEN.json');p=Path(f['packet006'])
    for path,key in ((base/'notebook.ipynb','notebook_sha256'),(base/'ASSETS.json','assets_sha256'),
                     (base/'PRIVATE_READBACK.json','private_receipt_sha256'),(p/'CONFIG.json','config_sha256'),(p/'SOURCE_OVERLAY.json','overlay_sha256')):
        if sha(path)!=f[key]:raise ValueError('Frozen packet changed')
    for name,digest in f['sources'].items():
        if sha(HERE/name)!=digest:raise ValueError('Launch source changed')
    cfg=read(p/'CONFIG.json');receipt_private(base/'PRIVATE_READBACK.json',cfg)
    for name,digest in read(p/'SOURCE_OVERLAY.json')['sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen006 source changed')
    return f
def submit(base,quota_receipt,api):
    """Root only. Original single_save_transport/save_once; no dataset mutation."""
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025 import provider_lifecycle as life
    from research.act_time_20261021.formal_contract import digest
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    base=Path(base);f=check(base);cfg=read(Path(f['packet006'])/'CONFIG.json');q=read(quota_receipt)
    if (q.get('kernel_ref')!=REF or q.get('provider_verified') is not True
        or not 0<=time.time()-q.get('observed_epoch',0)<=300
        or q.get('available_gpu_seconds',0)<f['session_timeout_seconds']):raise ValueError('Fresh actual GPU quota receipt required')
    claim=ROOT/'.runtime/act_time_kaggle_20261026/prospective006_claims'/('ACTTIME-KAGGLE-PROSPECTIVE-QUALIFICATION-20261026-001.json')
    if read(claim).get('nonce')!=f['nonce']:raise ValueError('Root host must claim exact prospective before dispatch')
    assets=read(base/'ASSETS.json')
    for ref in [x.removesuffix('/1') for x in f['dataset_refs']]:
        if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Input privacy/version changed')
        actual=indexed_complete(api,ref+'/1')
        if ref==f['private_ref']:
            row=read(base/'PRIVATE_READBACK.json')['datasets'][ref]
            if actual!={'access.json':row['files']['access.json']['bytes']}:raise ValueError('Private input layout differs')
        else:
            expected={row['source']:row['bytes'] for row in assets['package'].values() if row['ref']==ref}
            if ref.endswith('act-exact-runtime-cpu001-input'):expected={n:r['bytes'] for n,r in assets['runtime'].items()}
            if ref.endswith('doastra-original-cp313-environment-20261024-v2'):
                expected={r['relative_path']:r['size_bytes'] for r in assets['training_manifest']['assets']}
                expected['manifest.json']=39017
            if any(actual.get(n)!=size for n,size in expected.items()):raise ValueError('Frozen mounted assets missing')
    token=None
    for unused in range(12):
        response=api.kernels_list_with_response(mine=True,page_token=token,page_size=100)
        if any(r.ref.removeprefix('/code/')==REF for r in response.kernels or []):raise ValueError('Existing prospective ref; no replay')
        token=response.next_page_token
        if not token:break
    else:raise ValueError('Own kernel inventory incomplete')
    request=ApiSaveKernelRequest();request.slug=REF;request.new_title='acttime-prospective006'
    request.text=(base/'notebook.ipynb').read_text();request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=f['dataset_refs'];request.kernel_data_sources=[]
    request.session_timeout_seconds=f['session_timeout_seconds'];request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    operation=base/'lifecycle'
    life.create(operation,unit=cfg['plan_id'],kernel_ref=REF,notebook_sha256=f['notebook_sha256'],
        runtime_revision_sha256=sha(__file__),budget_seconds=f['session_timeout_seconds'],budget_snapshot_sha256=digest(f))
    write(operation/'REQUEST.json',request.to_dict());write(base/'QUOTA_ADMISSION.json',q)
    def send():
        with api.build_kaggle_client() as client,single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(request).to_dict()
    return life.save_once(operation,send)
def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--settings',required=True);p.add_argument('--packet006',required=True)
    p.add_argument('--destination',required=True);p.add_argument('--private-receipt',required=True);p.add_argument('--cap',required=True)
    p=sub.add_parser('freeze');p.add_argument('--packet006',required=True);p.add_argument('--destination',required=True)
    p.add_argument('--private-receipt',required=True);p.add_argument('--cap',required=True)
    p=sub.add_parser('check');p.add_argument('--base',required=True)
    p=sub.add_parser('submit');p.add_argument('--base',required=True);p.add_argument('--quota-receipt',required=True)
    args=parser.parse_args()
    if args.command in ('prepare','freeze'):
        if args.command=='prepare':
            from research.act_time_kaggle_20261026.revision006.prepare import prepare
            prepare(args.packet006,read(args.settings))
        result=freeze(args.packet006,args.destination,args.private_receipt,args.cap)
    elif args.command=='check':result=check(args.base)
    else:
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import dependency_check
        dependency_check()
        from research.kaggle_adapter_20261024 import account
        result=submit(args.base,args.quota_receipt,account.authenticated_api())
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
