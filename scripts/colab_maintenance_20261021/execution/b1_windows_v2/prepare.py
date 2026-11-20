"""Freeze the B1-only migration package without credentials, models or cloud calls."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
from binding import ROOT,SOURCE,INPUT_SHA,ORIGINAL_SHA,OWNER,POLICY,source_input,read,sha,write

HERE=Path(__file__).resolve().parent


def closure(root=ROOT):
    root=Path(root);inputs,contract=source_input(root)
    # B1's live closure excludes separately versioned ACT/MX/Can adapters.
    files=[HERE/name for name in ('binding.py','transport.py','consumer.py','host_runner.py','prepare.py','launch.py','sdk_websocket.py')]
    files += [root/SOURCE/name for name in contract['source_sha256']]
    files += [root/SOURCE/'CONTRACT.json',root/SOURCE/'WINDOWS_CONSUMER_INPUTS.json']
    files += [root/'AGENTS.md',root/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_common_20261021/allocation_transaction.py']
    files += [root/name for name in (
        'scripts/colab_maintenance_20261021/runtime/lifecycle.py',
        'scripts/colab_maintenance_20261021/runtime/lifecycle_v2.py',
        'scripts/colab_maintenance_20261021/runtime/capture.py',
        'scripts/colab_maintenance_20261021/runtime/windows_account_v1.py',
        'scripts/colab_cli_20261020/allocation_intent.py',
        'scripts/colab_cli_20261020/m2_v4/owner_identity.py')]
    guard=root/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if guard.is_file():files.append(guard)
    for name in ('scripts/colab_maintenance_20261021/runtime/wsl_short_transaction_v1.py',
                 'scripts/colab_maintenance_20261021/storage/readonly_drive.py'):
        path=root/name
        if path.is_file():files.append(path)
    # Existing pure SDK source only. Windows native dependencies are not copied.
    site=root/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
    for package in ('colab_cli','jupyter_kernel_client','html2text'):
        files += list((site/package).rglob('*.py'))
    files += list((site/'websocket').glob('*.py'))
    return sorted(set(files))


def package(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT)
    destination.mkdir(parents=True,exist_ok=False)
    files=closure();members={}
    for source in files:
        name=source.relative_to(ROOT).as_posix();target=destination/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if sha(source)!=sha(target):raise ValueError('Actual source copy differs: '+name)
        members[name]=dict(bytes=target.stat().st_size,sha256=sha(target))
    manifest=dict(schema='doastra.b1.windows.consumer_migration.v1',scope='E-WIN-B1-CONSUMER-01',
        owner_thread=OWNER,input_sha256=INPUT_SHA,original_contract_sha256=ORIGINAL_SHA,
        scientific_bytes_unchanged=True,old_ticket_forbidden=True,actual_VM=0,actual_cloud_POST=0,
        original_scientific_scope='3 main + 1 replay optimizer;4 forward;0native;no formal model',
        source_members=members,external_boundaries=['public verified allocation transaction','valid S access-only',
        'actual provider POST','Contents HTTP','Jupyter WSS','GPU compute','provider readback and release'])
    write(destination/'MIGRATION.json',manifest)
    archive=destination.with_suffix('.tar')
    with tarfile.open(archive,'x') as tf:
        for path in sorted(destination.rglob('*')):
            if path.is_file():tf.add(path,arcname=path.relative_to(destination).as_posix(),recursive=False)
    return dict(package=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),members=len(members),migration_sha256=sha(destination/'MIGRATION.json'))


def bind(output,run_dir,private_dir,access,sdk_credential,transaction,drive_adapter,qualification_only=False):
    """Owner-selected paths; this does not copy or read master credentials."""
    files=closure();source={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.name!='AGENTS.md'}
    for item in (transaction,drive_adapter):
        if item:
            path=ROOT/item['path']
            if sha(path)!=item['sha256']:raise ValueError('Dependency source differs')
            source[item['path']]=item['sha256']
    value=dict(schema='doastra.b1.windows.host_binding.v1',scope='E-WIN-B1-CONSUMER-01',owner_thread=OWNER,
        ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',
        input_sha256=INPUT_SHA,original_contract_sha256=ORIGINAL_SHA,policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        run_dir=str(Path(run_dir).resolve()),private_dir=str(Path(private_dir).resolve()),access_path=str(Path(access).resolve()),
        sdk_credential_path=str(Path(sdk_credential).resolve()),alias='b1-win-min-'+Path(run_dir).name,
        canonical_project_root=str(ROOT),
        scientific_task_id='B1-MIN-TRAIN',accelerator='T4',
        drive_transport_path=SOURCE+'/drive_transport.py',
        original_drive_transport_sha256=read(ROOT/SOURCE/'CONTRACT.json')['source_sha256']['drive_transport.py'],
        remote_prefix='/content/b1_windows_min_20261022',source_sha256=source,
        allocation_transaction=transaction,drive_adapter=drive_adapter,qualification_only=qualification_only)
    write(output,value)
    return dict(binding=str(output),sha256=sha(output),status='NEW_HOST_BINDING_NOT_A_PUBLIC_TICKET')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',required=True);a=p.parse_args()
    print(json.dumps(package(a.package)))
