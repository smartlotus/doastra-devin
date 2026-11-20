"""Build a credential-free deployment overlay; stage after original preparation."""
import argparse
import io
import json
from pathlib import Path
import shutil
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,read,sha,inside

ROOT=Path(__file__).resolve().parents[3]
PREFIX='research/mx_kaggle_20261026/private_exchange001/'
PLAN='4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719'
TRANSPORT='webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py'
NAMESPACE='webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/qualification/model_namespaces_v2/namespace-mx01.json'


def build(packet,output):
    packet=Path(packet);output=Path(output)
    if sha(packet/'MX_ENVIRONMENT.json')!=PLAN:raise ValueError('Original mounted007 plan required')
    files=read(packet/'MX_ENVIRONMENT.json')['files'];sources={}
    for name,ref in files.items():
        path=inside(packet,name)
        if sha(path)!=ref['sha256'] or path.stat().st_size!=ref['bytes']:raise ValueError('Frozen source changed')
        sources[name]=path
    sources['MX_ENVIRONMENT.json']=packet/'MX_ENVIRONMENT.json'
    extras={PREFIX+name:ROOT/PREFIX/name for name in ('binding.py','mailbox.py','runtime.py','packet.py','entry.py')}
    extras['research/act_time_20261021/formal_contract.py']=ROOT/'research/act_time_20261021/formal_contract.py'
    extras['MX_DRIVE_TRANSPORT.py']=ROOT/TRANSPORT;extras['MX_NAMESPACE.json']=ROOT/NAMESPACE
    if sha(extras['MX_DRIVE_TRANSPORT.py'])!='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1':raise ValueError('Drive source drift')
    if sha(extras['MX_NAMESPACE.json'])!='3de1de9909cca643edeca465fa02e1981ee270b43da488d0cbac7ec50fec9c53':raise ValueError('Namespace drift')
    for name,path in extras.items():
        if name in sources and sha(sources[name])!=sha(path):raise ValueError('Overlay cannot replace frozen source')
        sources[name]=path
    output.mkdir(parents=True,exist_ok=False);cold=output/'cold';cold.mkdir()
    rows={}
    for name,path in sorted(sources.items()):
        target=inside(cold,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        rows[name]=dict(bytes=target.stat().st_size,sha256=sha(target))
    manifest=dict(schema='mx.kaggle.execution-packet001',plan_sha256=PLAN,files=rows,overlay_files=sorted(extras),
                  actual_provider_calls=0,scientific_calls=0,formal_admitted=False)
    atomic(cold/'MX_EXECUTION_PACKET.json',manifest)
    archive=output/'MX_EXECUTION_PACKET.tar'
    with tarfile.open(archive,'x') as tf:
        for name in sorted([*rows,'MX_EXECUTION_PACKET.json']):
            raw=(cold/name).read_bytes();info=tarfile.TarInfo(name);info.mode=0o644;info.size=len(raw)
            tf.addfile(info,io.BytesIO(raw))
    result=dict(status='EXECUTABLE_PACKET_LOCAL_ONLY',archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
                manifest_sha256=sha(cold/'MX_EXECUTION_PACKET.json'),members=len(rows)+1)
    atomic(output/'PACKET.json',result);return result


def stage(source,manifest_sha,prepared_package):
    source,prepared_package=Path(source),Path(prepared_package)
    if sha(source/'MX_EXECUTION_PACKET.json')!=manifest_sha:raise ValueError('Caller-frozen overlay manifest required')
    value=read(source/'MX_EXECUTION_PACKET.json')
    if value['plan_sha256']!=PLAN or sha(prepared_package/'MX_ENVIRONMENT.json')!=PLAN:raise ValueError('Original prepared package required')
    for name in value['overlay_files']:
        path=inside(source,name);ref=value['files'][name]
        if sha(path)!=ref['sha256'] or path.stat().st_size!=ref['bytes']:raise ValueError('Overlay source drift')
        target=inside(prepared_package,name)
        if target.exists():
            if sha(target)!=ref['sha256']:raise ValueError('Never replace existing package source')
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as out:out.write(path.read_bytes())
    with (prepared_package/'MX_EXECUTION_PACKET.json').open('xb') as out:out.write((source/'MX_EXECUTION_PACKET.json').read_bytes())
    atomic(prepared_package/'MX_EXECUTION_OVERLAY.json',dict(manifest_sha256=manifest_sha,files={n:value['files'][n] for n in value['overlay_files']}))
    return dict(status='OVERLAY_STAGED_NOT_SCIENTIFIC_ADMISSION',files=len(value['overlay_files']))


def configure(settings,settings_sha,output):
    if sha(settings)!=settings_sha:raise ValueError('Root-frozen public settings required')
    cfg=read(settings);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    package=Path(cfg['preparation'])/'package'
    profile=cfg['job_profile']
    job=dict(profile,package_root=str(package),contract_path='MX_CONTRACT.json',
             contract_sha256='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd',
             run_root=cfg['run_root'],access_path=cfg['access_path'],exchange_base=cfg['exchange_base'],
             endpoint=cfg['endpoint'],resume=False,namespace=read(package/'MX_NAMESPACE.json'),
             transport_path=str(package/'MX_DRIVE_TRANSPORT.py'),
             transport_sha256='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1')
    atomic(output/'JOB.json',job)
    runtime={k:cfg[k] for k in ('preparation','control','public_result','wall_seconds','publication_seconds','stop_grace_seconds','endpoint','logical_base','boot_id')}
    runtime.update(schema='mx.kaggle.private-exchange-runtime001',plan_sha256=PLAN,automatic_replay=False,resume=False,
                   overlay_manifest_sha256=cfg['overlay_manifest_sha256'],
                   job_config=str((output/'JOB.json').resolve()),job_config_sha256=sha(output/'JOB.json'))
    atomic(output/'RUNTIME.json',runtime)
    return dict(runtime_config=str((output/'RUNTIME.json').resolve()),runtime_sha256=sha(output/'RUNTIME.json'),settings_sha256=settings_sha)


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    b=s.add_parser('build');b.add_argument('--packet',required=True);b.add_argument('--output',required=True)
    t=s.add_parser('stage');t.add_argument('--source',required=True);t.add_argument('--manifest-sha256',required=True);t.add_argument('--prepared-package',required=True)
    c=s.add_parser('configure');c.add_argument('--settings',required=True);c.add_argument('--sha256',required=True);c.add_argument('--output',required=True)
    a=p.parse_args()
    result=build(a.packet,a.output) if a.action=='build' else stage(a.source,a.manifest_sha256,a.prepared_package) if a.action=='stage' else configure(a.settings,a.sha256,a.output)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
