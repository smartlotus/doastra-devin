"""Offline source dataset and Kaggle notebook freeze; never submits or authenticates."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from . import vm_runner

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OLD_CONFIG=ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch009_remaining22/frozen001/CONFIG.json'
OLD_SHA='128e5ed93d0a88f0f8b49239cea21797e14a0b2e92dc9eea036d5fdd42d034f1'
TRANSPORT=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py'
INTEGRATION=HERE.parent/'suffix011_integration'
BUNDLE=ROOT/'.runtime/mx_suffix010_continuation_20261027/prepare001/build001/MX_SUFFIX010_PREPARATION.tar.gz'

read=vm_runner.read
sha=vm_runner.sha
write=vm_runner.write


def sources():
    return {'vm_runner.py':HERE/'vm_runner.py','diagnostics.py':HERE/'diagnostics.py','legacy_owned.py':HERE.parent/'suffix012_launch/legacy_owned.py',
            'adapter.py':INTEGRATION/'adapter.py','offline_builder.py':INTEGRATION/'offline_builder.py',
            'drive_transport_models_v2.py':TRANSPORT,'MX_SUFFIX010_PREPARATION.bin':BUNDLE}


def stage_code(output,dataset_id):
    """Only stage existing small files. Root publishes and full-byte verifies."""
    output=Path(output)
    if not dataset_id.startswith('lotus30/') or dataset_id.count('/')!=1:
        raise ValueError('Root private code dataset identity required')
    output.mkdir(parents=True,exist_ok=False)
    rows={}
    for name,path in sources().items():
        if path.is_symlink():raise ValueError('Regular source required')
        shutil.copyfile(path,output/name)
        rows[name]=dict(sha256=sha(output/name),bytes=(output/name).stat().st_size)
        if rows[name]['sha256']!=sha(path):raise ValueError('Staged copy differs')
    if rows['legacy_owned.py']['sha256']!='49786d157ae7a2ce949f64824545e6060428a7dda2f6df7c7f025a23cccf1472':
        raise ValueError('Original owned supervisor helper changed')
    if rows['MX_SUFFIX010_PREPARATION.bin']['sha256']!='01e12716ee64eaaa64ab0dd889a5a895507afcf47e3df1cd7c2ae01f1d7357b0':
        raise ValueError('Existing sealed package changed')
    write(output/'SOURCE_MANIFEST.json',dict(schema='mx.suffix013.diagnostics-code001',files=rows,provider_calls=0))
    write(output/'dataset-metadata.json',dict(title=dataset_id.split('/')[1],id=dataset_id,licenses=[dict(name='other')]))
    return dict(status='LOCAL_SOURCE_STAGED_NOT_PUBLISHED',dataset_id=dataset_id,
                source_manifest_sha256=sha(output/'SOURCE_MANIFEST.json'),
                files={**rows,'SOURCE_MANIFEST.json':dict(sha256=sha(output/'SOURCE_MANIFEST.json'),
                                                         bytes=(output/'SOURCE_MANIFEST.json').stat().st_size)},
                provider_calls=0)


def catalog():
    if sha(OLD_CONFIG)!=OLD_SHA:raise ValueError('Original exact six-mount catalog differs')
    old=read(OLD_CONFIG)
    return {key:old[key] for key in ('mounts','python_files','python_mount')},old['dataset_refs'][:5]


def notebook(cfg,digest):
    vm_runner.reject_secrets(cfg)
    base='/kaggle/input/datasets/'+cfg['source_input_receipt']['ref']
    body=('import hashlib,json,sys\nfrom pathlib import Path\n'
          'base=Path('+repr(base)+')\n'
          'raw=(base/"vm_runner.py").read_bytes()\n'
          'if hashlib.sha256(raw).hexdigest()!='+repr(cfg['source_input_receipt']['files']['vm_runner.py']['sha256'])+': raise RuntimeError("Pinned VM runner differs")\n'
          'if hashlib.sha256((base/"diagnostics.py").read_bytes()).hexdigest()!='+repr(cfg['source_input_receipt']['files']['diagnostics.py']['sha256'])+': raise RuntimeError("Pinned diagnostic helper differs")\n'
          'cfg='+repr(cfg)+'\n'
          'path=Path("/tmp/mx_suffix013_diagnostics_frozen_'+cfg['nonce']+'.json")\n'
          'with path.open("x",encoding="utf8") as stream: json.dump(cfg,stream,sort_keys=True,separators=(",",":"))\n'
          'if hashlib.sha256(path.read_bytes()).hexdigest()!='+repr(digest)+': raise RuntimeError("Frozen config differs")\n'
          'sys.path.insert(0,str(base))\nimport vm_runner\n'
          'if Path(vm_runner.__file__).resolve()!=base/"vm_runner.py": raise RuntimeError("Ambient VM runner refused")\n'
          'value=vm_runner.run(path,'+repr(digest)+')\n'
          'if not (value.get("terminal_provider_commit") and value.get("execution_status")=="COMPLETED" and value.get("wrapper_execution_closed") and not value.get("wrapper_error_type")): raise RuntimeError("MX suffix012 failed; redacted terminal evidence retained")\n')
    compile(body,'MX_SUFFIX012','exec')
    return dict(nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),
                              language_info=dict(name='python')),
                cells=[dict(id='mx-suffix012',cell_type='code',execution_count=None,metadata={},outputs=[],source=body.splitlines(True))])


def freeze(profile,expected,code_directory,output):
    if sha(profile)!=expected:raise ValueError('Root complete public profile SHA required')
    cfg=read(profile);vm_runner.reject_secrets(cfg)
    if cfg['provider_admission']!='PROVIDER_ADMISSION_PENDING' or cfg['provider_allocated'] is not False:
        raise ValueError('Root remains sole provider admission owner')
    code=Path(code_directory)
    actual={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in code.iterdir()
            if p.is_file() and p.name!='dataset-metadata.json'}
    source=cfg['source_input_receipt'];grant=cfg['private_input_receipt']
    for receipt in (source,grant):
        if (receipt['private'] is not True or type(receipt['version']) is not int or receipt['version']<1
                or receipt['full_byte_readback_verified'] is not True):
            raise ValueError('Actual root private full-byte publication receipts required')
    if source['ref']!=read(code/'dataset-metadata.json')['id'] or source['files']!=actual:
        raise ValueError('Root source publication differs from this exact code dataset')
    if (grant['files']['access.json']['sha256']!=cfg['bootstrap_sha256']
            or cfg['bootstrap_path']!='/kaggle/input/datasets/'+grant['ref']+'/access.json'):
        raise ValueError('Actual root slot binding differs')
    cfg.update(catalog()[0],source_manifest_sha256=actual['SOURCE_MANIFEST.json']['sha256'])
    cfg['endpoint']=cfg['kernel_ref']+'@'+cfg['nonce']
    cfg['bootstrap_expires_at_epoch']=grant['expires_at_epoch']
    vm_runner.check_profile(cfg)
    now=time.time()
    if grant['expires_at_epoch']<now+cfg['phase_seconds']['bootstrap']+cfg['phase_seconds']['preparation']+420+cfg['dispatch_seconds']:
        raise ValueError('Root grant cannot cover dispatch/bootstrap/setup/postsetup exchange')
    quota=cfg['quota_receipt']
    if (quota['kernel_ref']!=cfg['kernel_ref'] or quota['time_quota_verified'] is not True
            or not 0<=now-quota['observed_epoch']<=300 or quota['available_gpu_seconds']<cfg['total_seconds']):
        raise ValueError('Fresh actual root quota observation required')
    cfg.update(frozen_epoch=now,dispatch_deadline_epoch=now+cfg['dispatch_seconds'],not_after_epoch=now+cfg['total_seconds'])
    if sum(cfg['phase_seconds'].values())+cfg['dispatch_seconds']>cfg['total_seconds']:
        raise ValueError('Kernel envelope must include dispatch and every phase reserve')
    dataset_refs=catalog()[1]+[source['ref']+'/'+str(source['version']),grant['ref']+'/'+str(grant['version'])]
    cfg['dataset_refs']=dataset_refs
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    raw=json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()
    with (output/'CONFIG.json').open('xb') as stream:stream.write(raw)
    digest=sha(output/'CONFIG.json')
    write(output/'notebook.ipynb',notebook(cfg,digest))
    write(output/'kernel-metadata.json',dict(id=cfg['kernel_ref'],title=cfg['kernel_ref'].split('/')[1],
          code_file='notebook.ipynb',language='python',kernel_type='notebook',is_private=True,
          enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=dataset_refs,
          competition_sources=[],kernel_sources=[]))
    result=dict(status='NOTEBOOK_FROZEN_NOT_SUBMITTED',config_sha256=digest,
                notebook_sha256=sha(output/'notebook.ipynb'),kernel_ref=cfg['kernel_ref'],
                total_seconds=cfg['total_seconds'],phase_seconds=cfg['phase_seconds'],
                authorization_source=cfg['authorization_source'],automatic_replay=False,provider_calls=0,
                request_requirements=dict(session_timeout_seconds=cfg['total_seconds'],single_save=True,
                    exact_new_ref=True,no_replacement=True,root_live_relay_required=True),
                host_launch_config=str((output/'CONFIG.json').resolve()))
    write(output/'FROZEN.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('stage-code');p.add_argument('--output',required=True);p.add_argument('--dataset-id',required=True)
    p=sub.add_parser('freeze')
    for key in ('profile','sha256','code-directory','output'):p.add_argument('--'+key,required=True)
    args=parser.parse_args()
    result=stage_code(args.output,args.dataset_id) if args.command=='stage-code' else freeze(args.profile,args.sha256,args.code_directory,args.output)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
