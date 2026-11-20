"""Prospective MX host binding to the reviewed packet and current owned proxy."""
from pathlib import Path
import subprocess
import sys
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from research.pusht_host_repair_20261024.proxy_renew import RefreshingContents,original_proxy

def wrapper_path(root,b):
    p=(Path(root)/b['cloud_wrapper']['path']).resolve();p.relative_to(Path(root).resolve())
    if p.stat().st_size!=b['cloud_wrapper']['bytes'] or sha(p)!=b['cloud_wrapper']['sha256']:
        raise ValueError('Bound prospective cloud wrapper differs')
    prepared=read(Path(root)/b['prepared_path'])
    key='research/act_time_mix_20261021/formal_v1/cloud_entry.py'
    if prepared['files'][key]!=dict(bytes=p.stat().st_size,sha256=sha(p)):
        raise ValueError('Uploaded wrapper must equal frozen packet wrapper')
    return p

def validate_packet(root,b):
    root=Path(root).resolve();package=Path(b['local_package_root']).resolve();package.relative_to(root)
    prepared=read(root/b['prepared_path'])
    if (prepared['status']!='COMPLETE_INPUT_PACKET_FROZEN_HOST_ADMISSION_REQUIRED'
            or b['contract_path']!='MX_CONTRACT.json'
            or prepared['contract_path']!=b['contract_path']
            or prepared['contract_sha256']!=b['contract_sha256']
            or sha(package/b['contract_path'])!=b['contract_sha256']):
        raise ValueError('Exact frozen full input packet required')
    if any(b['references']['package'][k]!=prepared['source_packet_'+k] for k in ('bytes','sha256')):
        raise ValueError('Published packet differs from cold-verified input packet')
    for name,ref in prepared['files'].items():
        p=(package/name).resolve();p.relative_to(package)
        if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Prepared input changed: '+name)
    if read(package/'INPUT_DOWNLOADS.json')!=b['input_downloads'] or b['input_materialization']!='CLOUD_VERIFIED_INPUTS':
        raise ValueError('Original input download bindings required')
    code='''import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research.act_time_mix_20261021.formal_v1.cloud_inputs import metadata_ready
from research.act_time_mix_20261021.formal_v1.inputs import read
p=Path(sys.argv[1]);metadata_ready(p,read(p/'MX_CONTRACT.json'),read(p/'INPUT_DOWNLOADS.json'))
'''
    child=subprocess.run([sys.executable,'-I','-B','-c',code,str(package)],cwd=package,capture_output=True,text=True,timeout=60)
    if child.returncode:raise ValueError('Actual cold input metadata validation failed')
    return read(package/b['contract_path'])

def refreshing_contents(adapters,session,owned,b,run):
    def event(v):atomic(Path(run)/('PROXY_REFRESH_'+str(v['generation'])+'.json'),v)
    return RefreshingContents(adapters.contents(session),session.token_expires_at.timestamp(),owned['endpoint'],
        lambda:original_proxy(adapters.client,owned,b,adapters.contents),event)
