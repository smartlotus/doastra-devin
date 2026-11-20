"""Current executor admission, retaining the original formal36 scientific owner."""
from pathlib import Path
import hashlib
import tarfile
import time
from research.act_time_20261021.formal_contract import read,file_sha,validate as scientific_validate,digest
from .cold_prepare import EXECUTOR,SCOPE,asset
from .expected_contract import prediction

ROOT=Path(__file__).resolve().parents[2]
TASK='ACT-TIME-FORMAL36-001'
LEDGER='webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();binding=read(path)
    expected=dict(schema='act-time-archive.host.v1',scope=TASK,scientific_task_id=TASK,
        owner_thread=EXECUTOR,policy_mode='NO_USER_CAP',max_new_assignments=1,replacement_attempts=0,
        sdk_request=dict(variant='GPU',accelerator='T4',shape=0),qualification_only=False)
    if any(binding.get(k)!=v for k,v in expected.items()):raise ValueError('Exact current executor formal36 host required')
    baseline_path=root/'reports/pusht_formal_eval_20261024/suffix001/HOST_BINDING.json'
    if file_sha(baseline_path)!=binding['lifecycle_baseline_sha256']:
        raise ValueError('Existing lifecycle source closure differs')
    required_host=set(read(baseline_path)['source_sha256'])|{
        'research/act_time_formal_archive_20261024/'+name+'.py' for name in
        ('host','host_io','host_admission','host_access','launch')}
    required_host.add('research/pusht_host_repair_20261024/kernel_reconnect.py')
    if not required_host<=binding['source_sha256'].keys():raise ValueError('Actual lifecycle host source closure omitted')
    bootstrap={'bootstrap_packet.py':'research/pusht_dataset192_export_fix_20261023/bootstrap_packet.py',
               'common.py':'research/pusht_dataset192_cloud_20261022/common.py'}
    if binding.get('bootstrap')!=bootstrap:raise ValueError('Exact existing packet bootstrap required')
    if not set(bootstrap.values())<=binding['source_sha256'].keys():raise ValueError('Bootstrap source must be sealed')
    for name,sha in binding['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root)
        if file_sha(p)!=sha:raise ValueError('Frozen host dependency changed')
    for name in ('run_dir','private_dir','access_path','initial_access_generation','sdk_credential_path'):
        Path(binding[name]).resolve().relative_to(root)
    if (Path(binding['access_path']).resolve()==Path(binding['initial_access_generation']).resolve()
            or Path(binding['access_projection']).resolve()!=Path(binding['initial_access_generation']).resolve()):
        raise ValueError('Separate immutable initial access required')
    stage=(root/binding['stage_path']).resolve();stage.relative_to(root)
    plan_path=stage/'COLD_PLAN.json'
    if file_sha(plan_path)!=binding['cold_plan_sha256']:raise ValueError('Frozen cold plan differs')
    plan=read(plan_path)
    if plan['execution_owner_thread']!=EXECUTOR:raise ValueError('Cold executor differs')
    contract=read(asset(stage,plan['contract']))
    if (digest(contract['scientific_scope'])!=SCOPE or contract['task']!=TASK
            or contract['owner_thread']!=plan['scientific_owner_thread']
            or set(scientific_validate(contract,stage,require_bound=False))!={'checkpoint','selection'}):
        raise ValueError('Original scientific scope and unmaterialized assets required')
    if prediction(stage,contract)!=plan['expected_restored_contract']:
        raise ValueError('Host expected restored identity differs')
    for key in ('dataset_provider','environment_metadata','environment_archive_metadata','transport','namespace','bounded_io'):
        asset(stage,plan[key])
    namespace=read(asset(stage,plan['namespace']))
    if namespace.get('line')!='act_time' or namespace.get('parent_id')!='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO':
        raise ValueError('Original ACT-TIME namespace required before allocation')
    downloads=plan.get('preparation_downloads',[])
    if len(downloads)!=1:raise ValueError('One exact backbone download required')
    backbone=contract['bindings']['backbone'];row=downloads[0]
    if (row['asset']!={k:backbone[k] for k in ('path','bytes','sha256')}
            or any(row['provider'][k]!=backbone[k] for k in ('bytes','sha256'))):
        raise ValueError('Cold backbone provider identity differs')
    required={'research/act_time_formal_archive_20261024/'+name+'.py' for name in
        ('bootstrap','cold_prepare','cold_assets','cold_access','job_binding','cloud_entry','outer_launcher','readback','host_access')}
    if not required<=plan['source_sha256'].keys():raise ValueError('Cold scientific source closure incomplete')
    packet=(root/binding['source_packet_path']).resolve();packet.relative_to(root)
    if file_sha(packet)!=binding['source_packet_sha256']:raise ValueError('Sealed source packet differs')
    if packet.stat().st_size>32*1024**2:raise ValueError('Original source transport size exceeded')
    # Inspect the actual archive, not merely its preparation receipt.
    with tarfile.open(packet) as tf:
        members=tf.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)):raise ValueError('Duplicate source packet member')
        for m in members:
            p=Path(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name or 'private' in p.parts:
                raise ValueError('Unsafe sealed packet member')
            source=(stage/p).resolve();source.relative_to(stage)
            if source.stat().st_size!=m.size or hashlib.sha256(tf.extractfile(m).read()).hexdigest()!=file_sha(source):
                raise ValueError('Actual packet bytes differ from inspected stage')
        required_names=set(plan['source_sha256'])|{'COLD_PLAN.json'}
        required_names|={plan[k]['path'] for k in ('contract','dataset_provider','environment_metadata','environment_archive_metadata','transport','namespace','bounded_io')}
        if not required_names<=set(names):raise ValueError('Sealed packet omits required cold inputs')
    for name,sha in plan['source_sha256'].items():
        p=(stage/name).resolve();p.relative_to(stage)
        if file_sha(p)!=sha or binding['source_sha256'].get(p.relative_to(root).as_posix())!=sha:
            raise ValueError('Cloud and reviewed host source identities differ')
    if require_access:
        from research.act_time_20261021.formal_access import credential
        credential(binding['access_path'],file_sha(binding['initial_access_generation']),time.time()+2700)
    if ticket_path:
        ticket=read(ticket_path)
        fields=dict(status='ACT_TIME_FORMAL36_ARCHIVE_GPU_ADMITTED',scope=TASK,owner_thread=EXECUTOR,
            host_binding_sha256=file_sha(path),source_packet_sha256=binding['source_packet_sha256'],
            restored_contract_sha256=plan['expected_restored_contract']['sha256'])
        if any(ticket.get(k)!=v for k,v in fields.items()):raise ValueError('Exact prospective formal36 ticket required')
        ledger=read(root/LEDGER);rows=[r for r in ledger['reservations'] if r.get('ticket_sha256')==file_sha(ticket_path)]
        if ledger.get('coordinator_thread')!=EXECUTOR or len(rows)!=1 or any(rows[0].get(k)!=fields[k] for k in ('owner_thread','host_binding_sha256')):
            raise ValueError('Sole public resource reservation differs')
    return binding,plan,contract
