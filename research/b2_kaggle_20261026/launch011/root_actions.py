"""Explicit root operations reusing Can012 publication and original lifecycle.

No provider action at import. Preparation is local; credentials stay with root.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import prepare

ROOT=prepare.ROOT
sys.path.insert(0,str(ROOT))

def check(base):
    base=Path(base);v=prepare.read(base/'STAGING.json')
    if not v['staged'] or not v['bootstrap_bound']:raise ValueError('FINAL_STAGE_AND_BOOTSTRAP_REQUIRED')
    if set(p.name for p in (base/'input').iterdir())!=set(v['files'])|{'dataset-metadata.json'}:raise ValueError('EXACT_INPUT_SET')
    for name,row in v['files'].items():prepare.consume.verify(base/'input'/name,row)
    if prepare.sha(base/'notebook.ipynb')!=v['notebook_sha256'] or prepare.sha(base/'input/dataset-metadata.json')!=v['metadata_sha256']:raise ValueError('STAGING_CHANGED')
    return v

def engine(base):
    """Isolated module instance, no changes to Can source or another process."""
    path=ROOT/'research/can_kaggle_20261026/runtime012_stage/root_actions.py'
    spec=importlib.util.spec_from_file_location('b2_original_can_publish_engine',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    value=prepare.read(Path(base)/'STAGING.json')
    module.BASE=Path(base);module.REPORT=Path(base);module.DATASET=value['dataset_ref'].rsplit('/',1)[0]
    module.KERNEL=value['notebook_ref'];module.check=lambda:check(base)
    return module

def submit_once(api,base):
    base=Path(base);e=engine(base);v=check(base)
    receipt=prepare.read(base/'upload/READBACK.json')
    if receipt.get('status')!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or receipt.get('files')!=v['files'] or receipt.get('staging_sha256')!=prepare.sha(base/'STAGING.json'):
        raise ValueError('ORIGINAL_ASSET_READBACK_REQUIRED')
    boot=prepare.read(base/'BOOTSTRAP_BINDING.json');b=prepare.read(boot['readback_receipt'])
    mounts=prepare.read(base/'MOUNTS.json')
    if (b.get('full_byte_readback_verified') is not True or b.get('private') is not True or b.get('version')!=1
        or b.get('expires_at_epoch',0)<time.time()+600 or b.get('files',{}).get('access.json',{}).get('sha256')!=mounts['bootstrap_sha256']):
        raise ValueError('ACTUAL_ORIGINAL_PRIVATE_BOOTSTRAP_READBACK_REQUIRED')
    if e.metadata(api,boot['dataset_ref'].rsplit('/',1)[0])!=dict(private=True,version=1):raise ValueError('BOOTSTRAP_DATASET_CHANGED')
    if e.indexed_files(api,boot['dataset_ref'])!={'access.json':b['files']['access.json']['bytes']}:raise ValueError('BOOTSTRAP_INDEX_CHANGED')
    if e.metadata(api,e.DATASET)!=dict(private=True,version=1):raise ValueError('ASSET_DATASET_CHANGED')
    e.absent(api,'kernel',e.KERNEL)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    req=ApiSaveKernelRequest();req.slug=e.KERNEL;req.new_title=e.KERNEL.split('/')[1]
    req.text=(base/'notebook.ipynb').read_text();req.language='python';req.kernel_type='notebook'
    req.is_private=True;req.enable_gpu=False;req.enable_tpu=False;req.enable_internet=True
    req.dataset_data_sources=v['dataset_refs'];req.kernel_data_sources=[];req.session_timeout_seconds=2400
    req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    op=base/'lifecycle'
    e.lifecycle.create(op,unit='B2_HOLD005_EIGHT_DEVELOPMENT_ATTEMPTS',kernel_ref=e.KERNEL,
        notebook_sha256=v['notebook_sha256'],runtime_revision_sha256=prepare.sha(__file__),budget_seconds=2400,budget_snapshot_sha256=e.digest(v))
    intent=prepare.read(base/'INTENT.json')
    with (op/'BINDING_INTENT.json').open('x',encoding='utf8') as f:json.dump(intent,f,sort_keys=True,separators=(',',':'),allow_nan=False)
    e.atomic(op/'REQUEST.json',req.to_dict())
    def send():
        with api.build_kaggle_client() as client,e.single_save_transport(client):return client.kernels.kernels_api_client.save_kernel(req).to_dict()
    return e.lifecycle.save_once(op,send)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','create-once','readback','submit-once']);p.add_argument('--base',required=True);a=p.parse_args()
    if a.command=='check':result=check(a.base)
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api=authenticated_api();e=engine(a.base)
        result=e.create_once(api) if a.command=='create-once' else e.input_readback(api) if a.command=='readback' else submit_once(api,a.base)
    print(json.dumps(result,indent=2))
