"""Reconcile the completed original student run; no training or allocation."""
import os
from pathlib import Path
import time
from research.b1_confirmed_bootstrap_20261024 import host
from research.pusht_host_repair_20261024.recovery import audit_original,ReleaseOnly
from research.pusht_host_repair_20261024.proxy_renew import original_proxy
from research.pusht_formal_eval_20261024.ledger import durable_new,read
from research.pusht_formal_eval_20261024.models import sha
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
from scripts.colab_maintenance_20261021.runtime.capture import protect


def main():
    root=host.ROOT;report=root/'reports/b1_confirmed_bootstrap_20261024';run=report/'run001'
    bp=report/'HOST_BINDING_001.json'
    row=next(r for r in read(root/host.LEDGER)['reservations'] if r.get('ticket')=='B1_CONFIRMED_BOOTSTRAP_GPU_20261024_001')
    tp=root/row['ticket_file'];b,inputs,_=host.validate(bp,tp,require_access=False)
    owned,guard,child,observations=audit_original(run,bp,tp,b)
    if owned['endpoint']!='gpu-t4-s-usw1b2-psv5te5m6toh' or owned['notebook_uuid']!='e2668f74-0b62-4e5c-ad37-9986ad3e7a11':
        raise ValueError('Exact completed B1 assignment required')
    if (run/'STUDENT_RECOVERY_RELEASE_REQUEST.json').exists() or list(run.glob('release_*/REQUEST.json')):
        raise ValueError('Existing release intent requires GET-only reconciliation')
    final=read(run/'REMOTE_FINAL.json');ended=final['child_exit']
    started=dict(ended['child'],process_group=final['child_tree']['process_group'])
    context=dict(task_id=host.TASK,owner_thread=host.OWNER,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=inputs['packet_sha256'])
    ref=host.accept(final,started,ended,context)
    archive=Path(b['private_dir'])/'STUDENT_RESULT.tar'
    if archive.stat().st_size!=ref['bytes'] or sha(archive)!=ref['sha256']:raise ValueError('Independent original provider readback differs')
    host.validate_archive(archive,final['student_delivery'])
    attempt=Path(b['private_dir'])/'student_closeout001';attempt.mkdir(exist_ok=False);protect(attempt)
    durable_new(run/'STUDENT_CLOSEOUT_HANDOFF_001.json',dict(previous_guard=guard,previous_child=child,observations=observations,
        new_owner=identity(os.getpid()),source_sha256=sha(__file__),original_final_sha256=sha(run/'REMOTE_FINAL.json'),
        independent_archive_sha256=sha(archive),authority='User sole-coordinator continuation; original closed student evidence only',epoch=time.time()))
    adapters=host.DirectLive(b);adapters.setup(Path(b['private_dir']),closeout_only=True)
    restricted=ReleaseOnly(adapters.client.session.request,owned['endpoint']);adapters.client.session.request=restricted
    selected={}
    def contents(session):
        selected['session']=session
        return adapters.contents(session)
    original_proxy(adapters.client,owned,b,contents)
    from kernel_entry_v3 import open_runtime
    from kernel_timeout_v5 import KernelHTTP
    from send_diagnostics_v3 import install_send
    import transport
    http=transport.plain_session();install_send(http,attempt/'http_send')
    runtime=open_runtime(selected['session'],attempt/'kernel',http_session=KernelHTTP(http,selected['session'].url))
    try:
        remote=read(run/'REMOTE_BINDING.json')['base']
        code='from pathlib import Path\nimport sys\nassert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(started['boot_id'])+'\nsys.path.insert(0,'+repr(remote+'/source')+')\nfrom research.b1_formal30_20261024.job_launcher import group_members\nassert not group_members('+str(started['process_group'])+')\nprint("B1_ORIGINAL_STUDENT_GROUP_EMPTY")'
        outputs=runtime.execute_code(code,timeout=60)
        durable_new(attempt/'GROUP_OUTPUTS.json',dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs) or not any('B1_ORIGINAL_STUDENT_GROUP_EMPTY' in v.get('text','') for v in outputs):
            raise ValueError('Actual group closure unconfirmed')
    finally:runtime.stop()
    audit_original(run,bp,tp,b)
    acceptance=dict(context,status='FIRST_STUDENT_PROVIDER_AND_GROUP_VERIFIED',final=final,provider=ref,
        actual_group_check=True,independent_archive_sha256=sha(archive),group_check_sha256=sha(attempt/'GROUP_OUTPUTS.json'))
    durable_new(run/'STUDENT_ACCEPTANCE_RECOVERED.json',acceptance)
    durable_new(run/'STUDENT_RECOVERY_RELEASE_REQUEST.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],epoch=time.time(),maximum_control_POSTs=1))
    error=None
    try:adapters.client.unassign(owned['endpoint'])
    except Exception as exc:error=type(exc).__name__
    absent=all(v.endpoint!=owned['endpoint'] for v in adapters.client.list_assignments())
    release=dict(status='RELEASE_CONFIRMED' if absent else 'RELEASE_UNKNOWN',endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],control_POSTs=restricted.posts,error_type=error,observed_epoch=time.time())
    durable_new(run/'STUDENT_RECOVERY_RELEASE_RESULT.json',release)
    durable_new(run/'FINAL_ACCEPTANCE_RECOVERED.json',dict(acceptance,release=release))
    print(release['status'])


if __name__=='__main__':main()
