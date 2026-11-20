"""One original failed B1 assignment: verify saved evidence/group, then release."""
from pathlib import Path
import sys,json,hashlib,psutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.b1_formal30_20261024.host import validate,accept_failure,validate_failure_archive,DirectLive,TASK,OWNER
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider,release_exact
from scripts.colab_maintenance_20261021.runtime.capture import protect
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha

def main():
    report=ROOT/'reports/b1_formal30_20261024';run=report/'run001'
    b,inputs,_=validate(report/'HOST_BINDING_001.json',require_access=False)
    for row in read(run/'guard/CONTROLLER_STARTED.json').values():
        if isinstance(row,dict) and 'pid' in row:
            try:p=psutil.Process(row['pid'])
            except psutil.NoSuchProcess:continue
            if abs(p.create_time()-row['creation_epoch'])<.01:raise ValueError('Original host/guard still live')
    owned=read(run/'BINDING.json')
    if owned['notebook_uuid']!='95e13ba4-d493-4d58-ba24-717a1b9a037f' or owned['endpoint']!='gpu-t4-s-usw1b2-15qd16znmtyq1':
        raise ValueError('Exact failed assignment required')
    private=Path(b['private_dir']);attempt=private/'closed_failure_reconcile001';attempt.mkdir(exist_ok=False);protect(attempt)
    final=read(run/'REMOTE_FINAL.json');ended=final['child_exit'];started=dict(ended['child'],process_group=final['child_tree']['process_group'])
    context=dict(task_id=TASK,owner_thread=OWNER,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=inputs['packet_sha256'])
    proof=accept_failure(final,started,ended,context)
    archive=private/'STUDENT_RESULT.tar'
    if sha(archive)!=proof['sha256'] or archive.stat().st_size!=proof['bytes']:raise ValueError('Original independent readback differs')
    validate_failure_archive(archive,final['failure_delivery'])
    adapters=DirectLive(b);adapters.setup(private,closeout_only=True)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Original session required')
    from kernel_entry_v3 import open_runtime
    runtime=open_runtime(session,attempt/'kernel')
    try:
        base='/content/b1_formal30_95e13ba4d4934d58ba24717a1b9a037f'
        code='from pathlib import Path\nimport sys,json\nassert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(started['boot_id'])+'\nsys.path.insert(0,'+repr(base+'/source')+')\nfrom research.b1_formal30_20261024.job_launcher import group_members\nassert not group_members(1408)\nprint("B1_ORIGINAL_FAILED_GROUP_EMPTY")'
        outputs=runtime.execute_code(code,timeout=60)
        atomic(attempt/'GROUP_OUTPUTS.json',dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs) or not any('B1_ORIGINAL_FAILED_GROUP_EMPTY' in v.get('text','') for v in outputs):raise ValueError('Actual group closure unconfirmed')
        atomic(run/'FAILURE_ACCEPTANCE_RECOVERED.json',dict(context,status='CLOSED_FAILURE_PRESERVED',provider=proof,original_final_sha256=sha(run/'REMOTE_FINAL.json'),independent_archive_sha256=sha(archive),actual_group_check=True,scientific_completion=False))
    finally:runtime.stop()
    release=release_exact(run,OWNER,TASK,OfficialProvider(adapters.client,adapters.store))
    atomic(run/'FINAL_FAILURE_RECOVERED.json',dict(context,status='FAILED_BEFORE_TRAINING',provider=proof,release=release,scientific_completion=False))
    print(json.dumps(dict(status='FAILED_WORK_EVIDENCE_VERIFIED',release_status=release['status'])))

def release_closed():
    """Explicit dead-guard handoff using the existing exact-release-only adapter."""
    import os,time,uuid
    from research.pusht_host_repair_20261024.recovery import audit_original,ReleaseOnly
    from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
    from colab_cli.client import Assignment,Variant,Accelerator,Shape
    report=ROOT/'reports/b1_formal30_20261024';run=report/'run001';bp=report/'HOST_BINDING_001.json'
    ticket=ROOT/'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/resource_tickets/B1_FIRST_FORMAL30_STUDENT_GPU_20261024_001.json'
    b,_,_=validate(bp,ticket,require_access=False)
    owned,guard,child,observations=audit_original(run,bp,ticket,b)
    acceptance=read(run/'FAILURE_ACCEPTANCE_RECOVERED.json')
    if acceptance['actual_group_check'] is not True or acceptance['notebook_uuid']!=owned['notebook_uuid']:raise ValueError('Closed original failure evidence required')
    atomic(run/'CLOSEOUT_HANDOFF_001.json',dict(previous_guard=guard,previous_child=child,observations=observations,new_owner=identity(os.getpid()),authority='Current sole coordinator; preserve failed work and release original owned resource',acceptance_sha256=sha(run/'FAILURE_ACCEPTANCE_RECOVERED.json'),epoch=time.time()))
    adapters=DirectLive(b);adapters.setup(Path(b['private_dir']),closeout_only=True)
    api=adapters.client;restricted=ReleaseOnly(api.session.request,owned['endpoint']);api.session.request=restricted
    current=api._get_assignment(uuid.UUID(owned['notebook_uuid']),variant=Variant.GPU,accelerator=Accelerator.T4,shape=Shape(0))
    if not isinstance(current,Assignment) or current.endpoint!=owned['endpoint']:raise ValueError('Original UUID endpoint differs')
    audit_original(run,bp,ticket,b)
    atomic(run/'RECOVERY_RELEASE_REQUEST.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],maximum_control_POSTs=1,epoch=time.time()))
    error=None
    try:api.unassign(owned['endpoint'])
    except Exception as exc:error=type(exc).__name__
    absent=all(v.endpoint!=owned['endpoint'] for v in api.list_assignments())
    release=dict(status='RELEASE_CONFIRMED' if absent else 'RELEASE_UNKNOWN',endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],control_POSTs=restricted.posts,error_type=error,observed_epoch=time.time())
    atomic(run/'RECOVERY_RELEASE_RESULT.json',release)
    atomic(run/'FINAL_FAILURE_RECOVERED.json',dict(status='FAILED_BEFORE_TRAINING',provider=acceptance['provider'],release=release,scientific_completion=False))
    print(json.dumps(release))

if __name__=='__main__':
    if '--release-closed' in sys.argv:
        from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
        load_sdk();release_closed()
    else:main()
