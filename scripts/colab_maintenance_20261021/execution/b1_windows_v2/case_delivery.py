"""Produce the three authorized thin case artifacts; never create their run or VM."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from binding import ROOT,read,write,sha


def transaction():
    source=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/COORDINATION_EVENT_B1_LOCAL_QUAL_20261022_0755.json'
    value=read(source)['allocation_transaction']
    return dict(status=value['status'],path=value['bridge_path'],sha256=value['bridge_sha256'],
        public_module_path=value['module_path'],public_module_sha256=value['module_sha256'],
        canonical_default_lock=str(ROOT/value['canonical_default_lock']))


def owner_paths(kind):
    if kind=='can':
        return read(ROOT/'reports/branch3_can_r2_20261020/can_windows_r4_host_20261022/OWNER_REQUEST.json')
    # Reversible candidate paths only; original owners freeze/replace them before
    # public admission. No canonical run/private directory is created here.
    if kind=='act_time':
        run=ROOT/'reports/act_time_20261021/windows_case002/attempt001';private=ROOT/'.runtime/act_time_windows_case002/private'
    else:
        run=ROOT/'reports/act_time_mix_20261021/windows_r4/attempt001';private=ROOT/'.runtime/mx_windows_r4/private'
    return dict(run_dir=str(run),private_dir=str(private),access_path=str(private/'access_initial.json'),
        sdk_credential_path=str(ROOT/'.runtime/colab_cli_20261020/private/token.json'))


def deliver(kind,destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT);destination.mkdir(parents=True,exist_ok=False)
    paths=owner_paths(kind);candidate=destination/'HOST_BINDING_CANDIDATE.json'
    if Path(paths['run_dir']).exists():raise ValueError('Fresh canonical case run required; do not replay')
    if kind=='can':
        from can_prepare import bind
        from can_adapter import validate
        bind(candidate,paths['run_dir'],paths['private_dir'],paths['access_path'],paths['sdk_credential_path'],transaction())
    else:
        from finite_prepare import bind
        from finite_adapter import validate
        bind(kind,candidate,paths['run_dir'],paths['private_dir'],paths['access_path'],paths['sdk_credential_path'],transaction())
    b,_,_=validate(candidate,require_access=False)
    source=destination/'source_package';source.mkdir();members={}
    for name,digest in b['source_sha256'].items():
        origin=ROOT/name
        if sha(origin)!=digest:raise ValueError('Actual case closure drift: '+name)
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(origin,target)
        members[name]=dict(bytes=target.stat().st_size,sha256=sha(target))
    shutil.copyfile(ROOT/'AGENTS.md',source/'AGENTS.md')
    migration=dict(schema='doastra.windows.thin_case_migration.v2',scope=b['scope'],owner_thread=b['owner_thread'],
        ownership_revision=b['ownership_revision'],source_members=members,scientific_source_bytes_unchanged=True,
        actual_cloud_requests=0,actual_VM=0,old_tickets_forbidden=True)
    write(source/'MIGRATION.json',migration)
    archive=destination/'source_package.tar'
    with tarfile.open(archive,'x') as tf:
        for p in sorted(source.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(source).as_posix(),recursive=False)
    cold=destination/'clean_unpack';cold.mkdir()
    with tarfile.open(archive) as tf:tf.extractall(cold,filter='data')
    module_folder=cold/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
    if kind=='can':
        init='from can_adapter import source_packet;source_packet()'
    else:
        init=('from finite_adapter import PROFILES;from binding import ROOT,read,sha;'
            'p=PROFILES['+repr(kind)+'];assert sha(ROOT/p["case"])==p["case_sha"];'
            'c=read(ROOT/p["case"]);assert sha(ROOT/c["contract_path"])==c["contract_sha256"]')
    code=('import sys;sys.path.insert(0,sys.argv[1]);'+init+';'
        'from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk;load_sdk();'
        'from sdk_websocket import load_websocket;assert hasattr(load_websocket().WebSocketApp,"send_bytes");'
        'print("REAL_COLD_CASE_CONFIG_AND_SDK_INITIALIZATION_PASS_EXTERNAL_HTTP_WSS_BOUNDARY")')
    p=subprocess.run([sys.executable,'-B','-c',code,str(module_folder)],cwd=cold,capture_output=True,text=True)
    write(destination/'CLEAN_ENTRY.json',dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,actual_cloud_requests=0))
    if p.returncode:raise RuntimeError('Actual cold case entry failed: '+p.stderr[-2000:])
    access='NOT_MATERIALIZED_OWNER_SNAPSHOT_REQUIRED'
    try:validate(candidate,require_access=True);access='ACTUAL_PRIVATE_SHORT_FILE_VALID_AT_LOCAL_SAMPLE'
    except (FileNotFoundError,ValueError):pass
    value=dict(status='THIN_WINDOWS_CASE_SOURCE_READY_ORIGINAL_OWNER_FREEZE_AND_NEW_TICKET_REQUIRED',case_kind=kind,
        scope=b['scope'],candidate=str(candidate.relative_to(ROOT)),host_binding_sha256=sha(candidate),
        source_dependencies=len(members),migration_sha256=sha(source/'MIGRATION.json'),
        package=str(archive.relative_to(ROOT)),package_sha256=sha(archive),package_bytes=archive.stat().st_size,
        cold_entry_exit=0,cold_entry=p.stdout,initial_access_status=access,canonical_run_created=False,
        entry='scripts/colab_maintenance_20261021/execution/b1_windows_v2/launch.py --binding EXACT --ticket FRESH',
        actual_cloud_requests=0,actual_VM=0,actual_training_or_native_calls=0,
        unverified=['actual WSS connection','this exact cloud case computation/persistence/release'])
    write(destination/'DELIVERY.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['act_time','mx01','can'],required=True)
    p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(deliver(a.kind,a.output)))
