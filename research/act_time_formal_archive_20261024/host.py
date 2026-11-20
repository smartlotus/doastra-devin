"""Formal36 deployment on the existing exact-owned account lifecycle."""
from pathlib import Path
import time
from research.pusht_formal_act_20261024 import host as existing
from research.act_eval_suffix_20261024.host import Live as OriginalLive
from research.pusht_host_repair_20261024.proxy_renew import original_proxy,RefreshingContents
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_ledger import durable_new
from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import prepare as prepare_source
from .host_admission import validate,ROOT,TASK
from .cold_prepare import EXECUTOR
from .cold_access import identity
from .host_access import advance
from . import host_io


class Live(OriginalLive):
    def closeout_runtime(self,session):
        from research.pusht_host_repair_20261024.kernel_reconnect import connect
        return connect(self.binding,session,existing.base.transport)


def execute(b,plan,contract,guard,run,private,provider,capture,adapters,binding_path,ticket_path):
    run=Path(run);private=Path(private)
    owned=existing.acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    sessions=[];fresh=original_proxy(adapters.client,owned,b,lambda s:(sessions.append(s),adapters.contents(s))[1])
    remote='/content/act_time36_'+owned['notebook_uuid'].replace('-','')
    renewing=RefreshingContents(fresh['client'],fresh['expiry'],owned['endpoint'],
        lambda:original_proxy(adapters.client,owned,b,adapters.contents),
        lambda event:durable_new(run/('PROXY_'+str(event['generation'])+'.json'),event))
    client=existing.base.ConfirmingContents(renewing,base=remote,endpoint=owned['endpoint'],
        notebook_uuid=owned['notebook_uuid'],private=private/'bootstrap_uploads')
    runtime=adapters.runtime(sessions[0])
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60);durable_new(private/(label+'.json'),dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs):raise RuntimeError(label+' failed')
    def upload(path,name):
        client.upload(str(path),remote+'/'+name);back=private/('BACK_'+name.replace('/','_'))
        client.download(remote+'/'+name,str(back))
        if file_sha(back)!=file_sha(path):raise ValueError('Actual deployment readback differs')
    try:
        durable_new(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],base=remote))
        call('import json\nfrom pathlib import Path\nb=Path('+repr(remote)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n'
             '(b/"BOOT.json").write_text(json.dumps({"boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip()}))','CREATE')
        for name,relative in b['bootstrap'].items():upload(ROOT/relative,name)
        parts=private/'PACKET_UPLOAD';packet=prepare_source(ROOT/b['source_packet_path'],parts)
        for part in packet['parts']:upload(parts/part['name'],part['name'])
        upload(parts/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
        call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b))\n'
             'from bootstrap_packet import materialize\nmaterialize(b)\nfrom common import unpack,copy_evidence\n'
             'unpack(b/"SOURCE_PACKET.tar",b/"packet",'+str(packet['raw_bytes'])+')\ncopy_evidence(b/"packet",b)','MATERIALIZE_ONCE')
        client.download(remote+'/PACKET_REASSEMBLED.json',str(private/'PACKET_REASSEMBLED.json'))
        proof=read(private/'PACKET_REASSEMBLED.json')
        if proof['sha256']!=b['source_packet_sha256'] or proof['bytes']!=packet['raw_bytes']:
            raise ValueError('Actual source reassembly differs')
        client.download(remote+'/BOOT.json',str(private/'BOOT.json'))
        execution=dict(execution_owner_thread=EXECUTOR,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],
            boot_id=read(private/'BOOT.json')['boot_id'],remote_base=remote,
            initial_access_sha256=file_sha(b['initial_access_generation']),source_packet_sha256=b['source_packet_sha256'])
        durable_new(run/'EXECUTION.json',execution);durable_new(private/'EXECUTION.json',execution)
        upload(Path(b['initial_access_generation']),'private/access.json');upload(private/'EXECUTION.json','EXECUTION.json')
        access_identity=identity(contract,plan['expected_restored_contract']['sha256'],execution,
            read(ROOT/b['stage_path']/plan['namespace']['path']))
        from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
        from scripts.colab_maintenance_20261021.storage.readonly_drive import create
        from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
        route=FrozenRoute(existing.base.transport,export_mainline)
        durable_new(private/'PROCESS_ROUTE.json',route.receipt())
        def producer(audit,minimum):
            result=route.export(audit,minimum=minimum)
            if result.get('status')!='MAINLINE_ACCESS_V2_READY':raise ValueError('Actual access export failed')
            target=Path(result['access_path'])
            if file_sha(target)!=result['access_sha256']:raise ValueError('Exported access identity differs')
            return target
        def reader(request):
            candidate=private/'access_exchange'/request['request_id']/'CANDIDATE.json'
            class CandidateReader:
                def verify_bytes(self,*args):
                    return create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],candidate,
                        session=route.session()).verify_bytes(*args)
            return CandidateReader()
        def tick(sequence):
            path=private/('ACCESS_REQUEST_'+str(sequence)+'.json')
            try:renewing.download(remote+'/ACCESS_REQUEST.json',str(path));latest=read(path)
            except FileNotFoundError:latest=None
            return advance(latest,private=private,drive_factory=reader,identity=access_identity,base=remote,
                guard_access=b['access_path'],contents=renewing,producer=producer)
        host_io.dispatch(runtime,remote,execution,run,private)
        host_io.observe(renewing,tick,remote,execution,run,private,adapters.wait)
        route.check()
        final_reader=create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],b['access_path'],session=route.session())
        return host_io.collect(run,private,execution,plan,final_reader)
    finally:runtime.stop()


def confirm_closed(b,run,private,adapters):
    """Called only after independent results or explicit pre-science failure."""
    run=Path(run);private=Path(private)
    if not (run/'COMPUTE_DISPATCH_INTENT.json').exists():return True
    execution=read(run/'EXECUTION.json');owned=read(run/'BINDING.json')
    if any(execution[k]!=owned[k] for k in ('endpoint','notebook_uuid')):raise ValueError('Original assignment differs')
    if (run/'OUTER_NOT_DISPATCHED.json').exists():
        absent=read(run/'OUTER_NOT_DISPATCHED.json');intent=read(run/'OUTER_INTENT.json')
        if (absent.get('execution')!=execution or absent.get('child_created') is not False
                or absent.get('status') not in ('STOP_BEFORE_CHILD','CHILD_CREATION_FAILED')
                or intent.get('execution')!=execution or intent['owner']['boot_id']!=execution['boot_id']):
            raise ValueError('Explicit original no-child evidence required')
        probe_child=intent['owner']  # Require the outer supervisor's own group to have exited.
        outer=None
    else:
        outer=read(run/'OUTER_CHILD.json');ended=read(run/'OUTER_EXIT.json')
        probe_child=outer['child']
    if outer is not None and (outer.get('execution')!=execution or ended.get('execution')!=execution or ended.get('child')!=outer.get('child')
            or ended.get('stdout_closed') is not True or outer.get('process_group')!=outer['child']['pid']
            or outer['child']['boot_id']!=execution['boot_id']):raise ValueError('Exact original child exit required')
    accepted=run/'RAW_ACCEPTANCE.json'
    if outer is None:pass
    elif accepted.exists():
        if read(accepted)['execution']!=execution or ended.get('exit_code')!=0:raise ValueError('Accepted result owner differs')
    else:
        error=read(run/'CLOUD_FAILURE.json')
        if (error.get('scientific_dispatch_attempted') is not False or ended.get('exit_code')==0
                or any(error.get(k)!=execution[k] for k in ('endpoint','notebook_uuid','execution_owner_thread'))
                or error.get('contract_sha256')!=read(ROOT/b['stage_path']/'COLD_PLAN.json')['expected_restored_contract']['sha256']
                or error.get('owner_thread')!=read(ROOT/b['stage_path']/'COLD_PLAN.json')['scientific_owner_thread']
                or error.get('supervisor',{}).get('boot_id')!=execution['boot_id']):
            return False
    sessions=[];original_proxy(adapters.client,owned,b,lambda session:sessions.append(session))
    runtime=adapters.closeout_runtime(sessions[0])
    # Reuse the tested original boot/group check, with no process killing.
    from research.act_eval_suffix_20261024.group_probe import command,MARKER
    try:outputs=runtime.execute_code(command(probe_child),timeout=60)
    finally:runtime.stop()
    durable_new(private/('GROUP_PROBE_'+str(time.time_ns())+'.json'),dict(outputs=outputs))
    if any(o.get('output_type')=='error' for o in outputs) or MARKER not in [line.strip() for o in outputs for line in o.get('text','').splitlines()]:
        raise ValueError('Original boot/group closure not positively observed')
    durable_new(run/('GROUP_CLOSED_'+str(time.time_ns())+'.json'),dict(execution=execution,child=probe_child,observed_epoch=time.time()))
    return True


def run(binding_path,ticket_path,only_closeout=False):
    import sys
    if sys.platform!='win32':raise RuntimeError('Native Windows controller required')
    from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider,process_observation
    from scripts.colab_maintenance_20261021.runtime.capture import make_capture,protect
    b,plan,contract=validate(binding_path,ticket_path,require_access=not only_closeout)
    b=dict(b,project_root=str(ROOT));directory=Path(b['run_dir']);private=Path(b['private_dir'])
    if not directory.is_dir():raise ValueError('Original guard must create the run')
    private.mkdir(parents=True,exist_ok=True);protect(private)
    guard=read(directory/'guard/OWNER.json') if only_closeout else existing.guard_identity(directory)
    if process_observation(guard)['status']!='MATCH':raise ValueError('Original guard absent')
    live=Live(b);live.setup(private,closeout_only=only_closeout)
    provider=OfficialProvider(live.client,live.store);capture=make_capture(private/'SDK_RESPONSES')
    error=None;result=None;release=dict(status='RELEASE_DEFERRED_EXACT_EVIDENCE_REQUIRED')
    try:
        if not only_closeout:result=execute(b,plan,contract,guard,directory,private,provider,capture,live,binding_path,ticket_path)
    except BaseException as exc:error=existing.protected_error(private,'CONTROLLER_ERROR',exc)
    finally:
        try:
            if confirm_closed(b,directory,private,live):release=existing.closeout(b,directory,provider,capture,live)
        except Exception as exc:release=dict(status='RELEASE_DEFERRED_EXACT_EVIDENCE_REQUIRED',error_type=type(exc).__name__)
        durable_new(directory/('GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'),dict(error=error,release=release))
    if result is not None and error is None and release['status']=='RELEASE_CONFIRMED':
        name=('PAUSE_ACCEPTANCE.json' if result['status']=='FORMAL36_PAUSED_RAW_AUDIT_PASS_RELEASE_NOT_CONFIRMED'
              else 'FINAL_ACCEPTANCE.json')
        durable_new(directory/name,dict(result,release=release))
    return 0 if error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    parser.add_argument('--closeout',action='store_true');args=parser.parse_args()
    raise SystemExit(run(args.binding,args.ticket,args.closeout))
