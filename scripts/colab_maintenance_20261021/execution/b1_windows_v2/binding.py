"""B1-only Windows host migration; original scientific bytes stay immutable."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
INPUT_SHA='d457d32684ff7a87a3dc331a096a9a36725a204d16c59a6b378f071639ae4c54'
ORIGINAL_SHA='04c175b402a84add7bbd6b882830a9c2d53294d6db65169f86cba7f4b443a550'
OWNER='01a11e67-45f2-75d1-ac54-8e365ce67942'
POLICY='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'
SOURCE='reports/branch1_min_train_observe_v3_20261022'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source_input(root=ROOT):
    root=Path(root).resolve();folder=root/SOURCE
    path=folder/'WINDOWS_CONSUMER_INPUTS.json'
    if sha(path)!=INPUT_SHA or sha(folder/'CONTRACT.json')!=ORIGINAL_SHA:
        raise ValueError('Original B1 input or contract byte identity differs')
    value=read(path);contract=read(folder/'CONTRACT.json')
    if value['owner_thread']!=OWNER or value['scope']!='E-WIN-B1-CONSUMER-01':
        raise ValueError('B1-only original owner/scope required')
    for name,digest in contract['source_sha256'].items():
        target=(folder/name).resolve();target.relative_to(folder.resolve())
        if sha(target)!=digest:raise ValueError('Original frozen B1 member differs: '+name)
    for name,ref in value['immutable_sources'].items():
        if sha(root/ref['path'])!=ref['sha256']:raise ValueError('Immutable scientific/input member differs: '+name)
    for key in ('work_unit_id','work_unit_provider_ref','environment_provider_ref'):
        if value[key]!=contract[key]:raise ValueError('Original B1 provider/input binding differs: '+key)
    compute=value['exact_compute']
    if (compute['total_optimizer_updates'],compute['training_forwards'],compute['backwards'])!=(4,4,4):
        raise ValueError('Exact B1 3+1 workload required')
    return value,contract


def validate(binding_path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();binding=read(binding_path);inputs,contract=source_input(root)
    if binding.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2':raise ValueError('Explicit prospective ownership v2 binding required')
    if (binding.get('schema')!='doastra.b1.windows.host_binding.v1' or binding.get('owner_thread')!=OWNER
            or binding.get('scope')!='E-WIN-B1-CONSUMER-01' or binding.get('input_sha256')!=INPUT_SHA
            or binding.get('original_contract_sha256')!=ORIGINAL_SHA
            or binding.get('policy_mode')!=POLICY or binding.get('user_time_cap')!='NO_USER_CAP'
            or binding.get('user_CU_cap')!='NO_USER_CAP'):
        raise ValueError('Exact new B1 Windows host binding required')
    if binding.get('scientific_task_id')!='B1-MIN-TRAIN' or binding.get('accelerator')!='T4':
        raise ValueError('Exact B1 task and hardware required')
    if binding.get('sdk_request',{'variant':'GPU','accelerator':'T4','shape':0})!={'variant':'GPU','accelerator':'T4','shape':0}:
        raise ValueError('B1 request hardware differs')
    if binding.get('qualification_only') is False:
        if Path(binding['canonical_project_root']).resolve()!=root or not (root/'.git').exists():
            raise ValueError('Live consumer must use the original Git project root/canonical shared lock')
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):
        target=Path(binding[key]).resolve();target.relative_to(root)
        if '/branch1_min_train_observe_v3_20261022/run' in target.as_posix():
            raise ValueError('Original V3 run path cannot be reused')
    for path,digest in binding['source_sha256'].items():
        target=(root/path).resolve();target.relative_to(root)
        if sha(target)!=digest:raise ValueError('New consumer source drift: '+path)
    if require_access:
        value=read(binding['access_path'])
        if set(value)!={'access_token','expires_at_epoch','scopes'} or not value['access_token']:
            raise ValueError('Only existing S access-only credentials accepted')
        import time
        if value['expires_at_epoch']<=time.time()+300:raise ValueError('Actual access expiry cannot cover save safety')
    if ticket_path is not None:
        ticket=read(ticket_path)
        expected=dict(status='B1_WINDOWS_CONSUMER_ADMITTED',owner_thread=OWNER,scope='E-WIN-B1-CONSUMER-01',
            host_binding_sha256=sha(binding_path),input_sha256=INPUT_SHA,original_contract_sha256=ORIGINAL_SHA,
            resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',hardware='GPU',accelerator='T4')
        if any(ticket.get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact Windows public ticket required; V3 ticket forbidden')
    return binding,inputs,contract
