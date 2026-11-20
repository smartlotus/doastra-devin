"""Freeze ACT002 or MX-R4 on the same local Windows host, without science changes."""
from pathlib import Path
from binding import ROOT,POLICY,read,sha,write
from prepare import closure
from finite_adapter import PROFILES,CLOUD,CORE

D='webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'


def bind(kind,output,run_dir,private_dir,access,sdk_credential,transaction,qualification_only=False):
    profile=PROFILES[kind];case_path=ROOT/profile['case'];case=read(case_path)
    if sha(case_path)!=profile['case_sha']:raise ValueError('Exact original finite scientific case required')
    refs_path=ROOT/('reports/colab_maintenance_20261021/storage/ACT_TIME_PROVIDER_REFS.json' if kind=='act_time'
                   else 'reports/colab_maintenance_20261021/storage/MX01_R4_PROVIDER_REFS.json')
    namespace=D+'/qualification/model_namespaces_v2/namespace-'+kind+'.json'
    remote_transport=D+'/drive_transport_models_v2.py'
    here=Path(__file__).resolve().parent
    files=closure()+[here/name for name in ('finite_prepare.py','finite_adapter.py','finite_launcher.py')]+[case_path,ROOT/case['contract_path'],refs_path,ROOT/namespace,ROOT/remote_transport,ROOT/CLOUD,ROOT/CORE]
    if 'index' in profile:files.append(ROOT/profile['index'])
    drive='scripts/colab_maintenance_20261021/storage/readonly_drive.py';files.append(ROOT/drive)
    if transaction:
        files += [ROOT/transaction['path'],ROOT/transaction['public_module_path']]
    value=dict(schema='doastra.finite.windows.host_binding.v1',case_kind=kind,scope=profile['scope'],owner_thread=profile['owner'],
        ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',
        case_path=profile['case'],case_sha256=profile['case_sha'],scientific_task_id=case['task_id'],
        policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',accelerator='T4',
        sdk_request=dict(variant='GPU',accelerator='T4',shape=0),canonical_project_root=str(ROOT),
        run_dir=str(Path(run_dir).resolve()),private_dir=str(Path(private_dir).resolve()),access_path=str(Path(access).resolve()),
        sdk_credential_path=str(Path(sdk_credential).resolve()),alias=kind+'-win-'+Path(run_dir).name,
        remote_prefix='/content/'+kind+'_windows_min',references=read(refs_path),namespace_path=namespace,
        remote_transport_path=remote_transport,drive_transport_path=remote_transport,original_drive_transport_sha256=sha(ROOT/remote_transport),
        drive_adapter=dict(path=drive,sha256=sha(ROOT/drive)),allocation_transaction=transaction,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.name!='AGENTS.md'},qualification_only=qualification_only)
    write(output,value);return dict(binding=str(output),sha256=sha(output),scope=profile['scope'],actual_VM=0)
