"""Root-invoked MX012 owner preparation and one-save submission helpers.

Import and prepare_owner are offline. submit performs provider GETs and exactly
one guarded save only when root explicitly calls it with its authenticated API.
No authentication, credential export, observer or lifecycle implementation here.
"""
import argparse
import json
from pathlib import Path
import re
import time
import uuid

from research.mx_kaggle_20261028.suffix012_launch import build, vm_runner

ROOT=Path(__file__).resolve().parents[3]
read=vm_runner.read
sha=vm_runner.sha
write=vm_runner.write
CONTRACT=vm_runner.CONTRACT


def prepare_owner(output,kernel_ref):
    """Original producer/guard/Hook structure; zero grants and provider calls."""
    from research.mx_formal_archive_20261024 import access_producer as producer
    if not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]{1,70}',kernel_ref):
        raise ValueError('Exact root-owned new kernel ref required')
    out=Path(output).resolve();out.relative_to(ROOT)
    cold=ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/cold'
    if sha(cold/'MX_CONTRACT.json')!=CONTRACT:raise ValueError('Original scientific contract differs')
    nonce=uuid.uuid4().hex
    relative='.runtime/mx_formal_v1/private/suffix012/'+nonce
    private=ROOT/relative
    registration=dict(line='mx01',owner_thread=producer.OWNER_THREAD,
        namespace_parent_id=producer.ENV_ID,namespace_manifest_sha256=producer.NAMESPACE_SHA,
        producer_sha256=sha(producer.__file__),scope_id='MX-SUFFIX012-'+nonce,
        owner_private_active_path=relative+'/guard/access.json',binding_state='BOUND',
        execution_contract_sha256=CONTRACT,data_manifest_sha256=sha(cold/'inputs/data/manifest.json'),
        model_manifest_sha256=sha(cold/'inputs/model/MODEL_MANIFEST.json'))
    producer.validate_registration(registration)
    out.mkdir(parents=True,exist_ok=False)
    write(out/'REGISTRATION.json',registration)
    host=dict(host_private=str(private/'exchange'),guard_active_path=str(private/'guard/access.json'),
        registration_path=str(out/'REGISTRATION.json'),namespace_path=str(ROOT/producer.NAMESPACE_REL),route_mode='AUTO_EXISTING')
    write(out/'HOST_TEMPLATE.json',host)
    profile=read(build.HERE/'ROOT_PROFILE_TEMPLATE.json')
    profile.update(kernel_ref=kernel_ref,nonce=nonce,home='/tmp/mx-suffix012-'+nonce,
                   logical_base='/mx/suffix012/'+nonce,host_template_sha256=sha(out/'HOST_TEMPLATE.json'))
    write(out/'SETTINGS.json',profile)
    prepared=dict(schema='mx.suffix012.owner001',nonce=nonce,kernel_ref=kernel_ref,
        logical_base=profile['logical_base'],registration_sha256=sha(out/'REGISTRATION.json'),
        host_template_sha256=sha(out/'HOST_TEMPLATE.json'),settings_sha256=sha(out/'SETTINGS.json'),
        provider_calls=0,scientific_updates=0,scientific_episodes=18,
        inherited_updates=500,inherited_episodes=6,inherited_episode_outcomes=dict(success=4,failure=2),
        inherited_elapsed_upper_s=5287.942817069,actual009_elapsed_s=None,
        automatic_replay=False,authorization_source=vm_runner.AUTHORITY,
        operational_tranche_seconds=9000,supervisor_seconds=6040,proposal_wall_seconds=4800,
        owner_export='research.mx_kaggle_20261026.private_exchange001.launch005.root_setup.export',
        note='Offline declarations only; producer validation does not grant run/resource or scientific acceptance')
    write(out/'PREPARED.json',prepared)
    return out


def frozen(base):
    base=Path(base);cfg=read(base/'CONFIG.json');f=read(base/'FROZEN.json')
    if (sha(base/'CONFIG.json')!=f['config_sha256'] or sha(base/'notebook.ipynb')!=f['notebook_sha256']
            or f['kernel_ref']!=cfg['kernel_ref'] or cfg['total_seconds']!=9000
            or f['automatic_replay'] is not False):
        raise ValueError('Exact frozen suffix012 source/budget required')
    vm_runner.check_profile(cfg)
    expected_refs=build.catalog()[1]+[cfg[key]['ref']+'/'+str(cfg[key]['version'])
                                     for key in ('source_input_receipt','private_input_receipt')]
    if cfg['dataset_refs']!=expected_refs:
        raise ValueError('Exact original and root-published dataset versions required')
    now=time.time()
    if now>cfg['dispatch_deadline_epoch'] or now+sum(cfg['phase_seconds'].values())>cfg['not_after_epoch']:
        raise TimeoutError('Frozen dispatch/whole-pipeline window exhausted; no submit')
    quota=cfg['quota_receipt']
    if (quota['kernel_ref']!=cfg['kernel_ref'] or quota['time_quota_verified'] is not True
            or not 0<=now-quota['observed_epoch']<=300 or quota['available_gpu_seconds']<9000):
        raise ValueError('Fresh exact actual root quota receipt required')
    if (base/'lifecycle').exists():raise FileExistsError('Existing submission intent; reconcile only')
    return cfg,f


def sdk_types():
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    return ApiSaveKernelRequest,KernelExecutionType


def build_request(base):
    """Offline SDK request construction; no send and no lifecycle directory."""
    cfg,f=frozen(base);Request,Execution=sdk_types();request=Request()
    request.slug=cfg['kernel_ref'];request.new_title=cfg['kernel_ref'].split('/')[1]
    request.text=(Path(base)/'notebook.ipynb').read_bytes().decode('utf8')
    request.language='python';request.kernel_type='notebook';request.is_private=True
    request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=cfg['dataset_refs'];request.kernel_data_sources=[]
    request.session_timeout_seconds=9000;request.machine_shape='NvidiaTeslaT4'
    request.kernel_execution_type=Execution.SAVE_AND_RUN_ALL
    return request,cfg,f


def target_absent(api,kernel_ref):
    """Original authenticated mine inventory; missing/403 GET is not absence."""
    token=None;seen_tokens=set();seen_refs=set()
    for unused in range(12):
        response=api.kernels_list_with_response(mine=True,user='lotus30',page_token=token,page_size=100)
        if response is None:raise ValueError('Own kernel inventory unavailable')
        for row in response.kernels or []:
            ref=row.ref.removeprefix('/code/')
            if ref==kernel_ref:raise ValueError('Existing exact kernel ref; no replay/replacement')
            if ref in seen_refs:raise ValueError('Own inventory repeated or changed')
            seen_refs.add(ref)
        next_token=response.next_page_token
        if not next_token:return dict(target_absent=True,own_notebook_count=len(seen_refs))
        if next_token in seen_tokens:raise ValueError('Own inventory cursor repeated')
        seen_tokens.add(next_token);token=next_token
    raise ValueError('Own inventory exceeds bounded scope')


def submit(base,api):
    """ROOT ONLY explicit action. GET preflight then original one-save journal."""
    from research.b1_remaining_kaggle_20261025 import provider_lifecycle as life
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    request,cfg,f=build_request(base);base=Path(base)
    for ref in cfg['dataset_refs']:
        identity,version=ref.rsplit('/',1)
        if not version.isdigit() or metadata(api,identity)!=dict(private=True,version=int(version)):
            raise ValueError('Exact dataset privacy/version changed')
    inventory=target_absent(api,cfg['kernel_ref'])
    # All potentially slow GET checks finish before the immutable attempt. Never
    # silently replace an expired quota/deadline receipt or refresh credentials.
    frozen(base)
    operation=base/'lifecycle'
    life.create(operation,unit=cfg['nonce'],kernel_ref=cfg['kernel_ref'],
        notebook_sha256=f['notebook_sha256'],runtime_revision_sha256=cfg['source_input_receipt']['files']['vm_runner.py']['sha256'],
        budget_seconds=9000,budget_snapshot_sha256=f['config_sha256'])
    write(operation/'REQUEST.json',request.to_dict())
    write(operation/'PREFLIGHT.json',dict(inventory=inventory,checked_epoch=time.time(),
          quota_receipt=cfg['quota_receipt'],automatic_replay=False))
    def send():
        with api.build_kaggle_client() as client,single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(request).to_dict()
    result=life.save_once(operation,send)
    actual=read(operation/'SUBMISSION.json')
    if actual['ref']!=cfg['kernel_ref']:
        raise ValueError('Provider returned foreign canonical ref; preserve one saved response, no retry')
    return result


def observer_argv(base,prepared,output,sdk_python,host_python=None):
    """Return existing observer CLI; caller starts it once after exact save."""
    base,prepared=Path(base).resolve(),Path(prepared).resolve()
    cfg=read(base/'CONFIG.json');f=read(base/'FROZEN.json')
    p=read(prepared/'PREPARED.json');s=read(base/'lifecycle/SUBMISSION.json')
    if (sha(base/'CONFIG.json')!=f['config_sha256'] or sha(base/'notebook.ipynb')!=f['notebook_sha256']
            or f['kernel_ref']!=cfg['kernel_ref'] or f['automatic_replay'] is not False
            or cfg['nonce']!=p['nonce'] or cfg['kernel_ref']!=p['kernel_ref'] or cfg['kernel_ref']!=s['ref']
            or type(s['kernel_id']) is not int or type(s['version']) is not int
            or s['kernel_id']<=0 or s['version']<=0
            or sha(prepared/'REGISTRATION.json')!=p['registration_sha256']
            or sha(prepared/'HOST_TEMPLATE.json')!=p['host_template_sha256']
            or cfg['host_template_sha256']!=p['host_template_sha256']):
        raise ValueError('Exact prepared/submitted owner binding required')
    import sys
    return [host_python or sys.executable,'-B','-m',
            'research.mx_kaggle_20261026.private_exchange001.launch005.observer',
            '--base',str(base),'--prepared',str(prepared),'--output',str(Path(output).resolve()),
            '--sdk-python',str(sdk_python)]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--kernel-ref',required=True)
    args=parser.parse_args();print(prepare_owner(args.output,args.kernel_ref))
