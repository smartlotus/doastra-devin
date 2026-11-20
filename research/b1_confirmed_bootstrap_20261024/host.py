"""B1 T1 host; exact lifecycle release only after student evidence and closure."""
from pathlib import Path,PurePosixPath
import sys,time,json,tarfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
sys.path.append(str(ROOT/'reports/branch1_fresh120_prepare_20261024/host'))
from binding import read,write,sha,POLICY
from consumer import guard_identity
from host_runner import acquire,closeout
from direct_live import DirectLive as OriginalDirectLive,validate_route
from exchange_direct import Exchange
from send_diagnostics_v3 import protected_error
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider,process_observation
from scripts.colab_maintenance_20261021.runtime.capture import make_capture,protect
from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import prepare
from research.pusht_host_repair_20261024.proxy_renew import RefreshingContents,original_proxy
from research.b1_bootstrap_confirmation_20261024.upload_confirmation import ConfirmingContents
from research.b1_confirmed_bootstrap_20261024.predecessor import validate_predecessor

TASK='B1-CONFIRMED-BOOTSTRAP-20261024'
ALLOCATION_SCOPE='B1-CONFIRMED-BOOTSTRAP-20261024'
OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf'
LEDGER='webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'


class DirectLive(OriginalDirectLive):
    def runtime(self,session):
        from kernel_entry_v3 import open_runtime
        from kernel_timeout_v5 import KernelHTTP
        from send_diagnostics_v3 import install_send
        import transport
        self._kernel_sequence=getattr(self,'_kernel_sequence',0)+1
        private=Path(self.binding['private_dir'])/('kernel_entry_successor_'+str(self._kernel_sequence).zfill(3))
        private.mkdir(parents=True,exist_ok=False)
        http=transport.plain_session();install_send(http,private/'http_send_diagnostics')
        return open_runtime(session,private,http_session=KernelHTTP(http,session.url))


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();b=read(path)
    validate_predecessor(root,b)
    prior=root/'reports/b1_formal30_20261024/run001/FINAL_FAILURE_RECOVERED.json'
    if sha(prior)!=b['prior_failure_sha256'] or read(prior).get('release',{}).get('status')!='RELEASE_CONFIRMED':
        raise ValueError('Original failed assignment must remain closed and release-confirmed')
    if Path(b['run_dir']).resolve()==prior.parent.resolve():
        raise ValueError('Successor cannot reopen original run')
    expected=dict(schema='b1.confirmed-bootstrap.host.v1',scope=ALLOCATION_SCOPE,scientific_task_id=TASK,owner_thread=OWNER,
        sdk_request=dict(variant='GPU',accelerator='T4',shape=0),max_new_assignments=1,replacement_attempts=0,
        policy_mode=POLICY,ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2')
    if any(b.get(k)!=v for k,v in expected.items()):raise ValueError('Exact first formal B1 host required')
    if Path(b['canonical_project_root']).resolve()!=root:raise ValueError('Wrong project root')
    validate_route(b)
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root)
        if sha(p)!=digest:raise ValueError('Frozen host source differs: '+name)
    for name in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[name]).resolve().relative_to(root)
    if sha(root/b['inputs_path'])!=b['inputs_sha256']:raise ValueError('Frozen inputs differ')
    inputs=read(root/b['inputs_path']);scope=read(root/inputs['scope_path'])
    if sha(root/inputs['scope_path'])!=inputs['scope_sha256']:raise ValueError('Original scientific scope differs')
    if (scope.get('task_id')!=TASK or scope.get('prior_failure_sha256')!=b['prior_failure_sha256']
            or scope.get('original_run_reopened') is not False
            or scope.get('immediate_predecessor_sha256')!=b['immediate_predecessor_sha256']):
        raise ValueError('Explicit new successor scope and preserved failed predecessor required')
    if (scope['model']['id']!='dose30_seed886101' or scope['model']['final_updates']!=10000
            or scope['student_delivery']['root']!=941001 or scope['student_delivery']['max_episodes']!=1
            or scope['approved_hardware']['new_assignments_max']!=1 or scope['approved_hardware']['automatic_replacements']!=0):
        raise ValueError('Registered scientific work differs')
    for path_key,sha_key in [('packet_path','packet_sha256'),('index_path','index_sha256'),('exposure_path','exposure_sha256')]:
        p=(root/inputs[path_key]).resolve();p.relative_to(root)
        if sha(p)!=inputs[sha_key]:raise ValueError('Bound task input differs: '+path_key)
    if inputs['job_config']['source_index_sha256']!=inputs['index_sha256']:raise ValueError('Job/index identity differs')
    exposure=read(root/inputs['exposure_path'])
    if (exposure.get('root')!=941001 or exposure.get('status')!='DISCLOSED_LOCAL_COVERAGE_BOUND_PROVIDER_TUPLE_CHECK_REQUIRED'
            or exposure.get('global_remote_nonuse_claimed') is not False):
        raise ValueError('Actual bounded historical exposure disclosure required')
    for row in exposure['evidence']:
        p=(root/row['path']).resolve();p.relative_to(root)
        if sha(p)!=row['sha256']:raise ValueError('Exposure evidence changed')
    for key,expected_sha,expected_bytes in (
            ('source_publication_path',inputs['packet_sha256'],(root/inputs['packet_path']).stat().st_size),
            ('offline_publication_path','869cde983f5905631888dc233b29861ddc976d6fcad87f453751a78b3788ae50',9082880)):
        publication=read(root/inputs[key]);ref=publication['provider_receipt']
        if (publication.get('status')!='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED'
                or ref.get('sha256')!=expected_sha or ref.get('bytes')!=expected_bytes
                or ref.get('line')!='b1' or ref.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
                or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')):
            raise ValueError('Exact independently read-back publication required')
        if key=='offline_publication_path' and inputs['job_config']['offline_input']!=ref:
            raise ValueError('Job offline input differs from actual publication')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+1290:
            raise ValueError('Actual credential reserve unavailable')
    if ticket_path:
        ticket=read(ticket_path)
        expected=dict(status='B1_CONFIRMED_BOOTSTRAP_GPU_ADMITTED',scope=ALLOCATION_SCOPE,owner_thread=OWNER,
            host_binding_sha256=sha(path),inputs_sha256=b['inputs_sha256'],hardware='GPU',accelerator='T4',
            max_new_assignments=1,replacement_attempts=0,resource_policy_mode=POLICY)
        if any(ticket.get(k)!=v for k,v in expected.items()):raise ValueError('Exact public ticket required')
        ledger=read(root/LEDGER)
        rows=[v for v in ledger['reservations'] if v.get('ticket_sha256')==sha(ticket_path)]
        if ledger.get('coordinator_thread')!=OWNER or len(rows)!=1 or rows[0].get('host_binding_sha256')!=sha(path):
            raise ValueError('Original public ledger reservation required')
    return b,inputs,scope


def accept(final,started,ended,context):
    if any(final.get(k)!=v for k,v in context.items()):raise ValueError('Final task identity differs')
    owner={k:started[k] for k in ('pid','start_ticks','boot_id')}
    tree=final.get('child_tree',{})
    if (ended.get('child')!=owner or final.get('child_exit')!=ended or ended.get('stdout_closed') is not True
            or ended.get('exit_code')!=0 or tree.get('original_child')!=owner
            or tree.get('process_group')!=started['process_group'] or tree.get('members')!=[]
            or tree.get('status')!='EXACT_CHILD_PROCESS_GROUP_EMPTY'):
        raise ValueError('Exact cloud child and process-group closure required')
    if final.get('status')!='B1_STUDENT_PROVIDER_SAVED_GROUP_CLOSED' or final.get('actual_formal_updates')!=10000 or final.get('qualification_updates')!=3:
        raise ValueError('Full registered training/student evidence missing')
    student=final['student_delivery'];ref=student['provider']
    if (student.get('status')!='STUDENT_EVIDENCE_PROVIDER_VERIFIED' or student.get('root')!=941001
            or ref.get('line')!='b1' or ref.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
            or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')
            or type(ref.get('bytes')) is not int or not 0<ref['bytes']<=161*1024**2):
        raise ValueError('Exact student provider result required')
    return ref


def validate_archive(path,student):
    with tarfile.open(path) as archive:
        members=archive.getmembers();names=[m.name for m in members]
        if len(set(names))!=len(names) or sum(m.size for m in members)>160*1024**2:
            raise ValueError('Student archive count/capacity differs')
        for m in members:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:
                raise ValueError('Unsafe student archive member')
        row=json.load(archive.extractfile('student_delivery/RESULT.json'))
        expected={k:v for k,v in student.items() if k not in ('status','provider','release_requires')}
        if {k:v for k,v in row.items() if k!='status'}!=expected:
            raise ValueError('Independent archived student evidence differs from final')
    return True


def accept_failure(final,started,ended,context):
    if final.get('status')!='B1_CLOSED_INCOMPLETE_EVIDENCE':raise ValueError('Explicit incomplete outcome required')
    if any(final.get(k)!=v for k,v in context.items()):raise ValueError('Failure task differs')
    owner={k:started[k] for k in ('pid','start_ticks','boot_id')};tree=final['child_tree']
    if (ended.get('child')!=owner or ended.get('stdout_closed') is not True or final.get('child_exit')!=ended
            or tree.get('original_child')!=owner or tree.get('process_group')!=started['process_group']
            or tree.get('members')!=[] or tree.get('status')!='EXACT_CHILD_PROCESS_GROUP_EMPTY'):
        raise ValueError('Failure child group is not closed')
    failure=final['failure_delivery'];ref=failure['provider']
    if (failure.get('status')!='CLOSED_FAILURE_OUTPUTS_PROVIDER_SAVED' or failure.get('child_tree')!=tree
            or failure.get('child_exit')!=ended or any(failure.get(k)!=v for k,v in context.items())
            or ref.get('line')!='b1' or ref.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
            or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')
            or type(ref.get('bytes')) is not int or not 0<ref['bytes']<=513*1024**2):
        raise ValueError('Failure archive provider evidence required')
    return ref


def validate_failure_archive(path,failure):
    with tarfile.open(path) as archive:
        members=archive.getmembers()
        if len({m.name for m in members})!=len(members) or sum(m.size for m in members)>513*1024**2:
            raise ValueError('Failure archive size/member ambiguity')
        for member in members:
            if not member.isfile() or PurePosixPath(member.name).is_absolute() or '..' in PurePosixPath(member.name).parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe failure archive')
        summary=json.load(archive.extractfile('FAILURE_SUMMARY.json'))
        if {k:v for k,v in summary.items() if k!='status'}!={k:v for k,v in failure.items() if k not in ('status','provider')}:
            raise ValueError('Archived failure differs from closed final')
    return True


def tick_exchange(client,latest,exchange,state):
    client.ensure()
    exchange.session=latest['session']
    return exchange.tick(state)


def execute(b,inputs,scope,guard,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact assigned session required')
    remote='/content/b1_formal30_'+owned['notebook_uuid'].replace('-','')
    latest={'session':session}
    def make_contents(fresh):
        latest['session']=fresh
        return adapters.contents(fresh)
    def proxy_event(value):write(run/('PROXY_REFRESH_'+str(value['generation'])+'.json'),value)
    client=RefreshingContents(adapters.contents(session),session.token_expires_at.timestamp(),owned['endpoint'],
        lambda:original_proxy(adapters.client,owned,b,make_contents),proxy_event)
    bootstrap_client=ConfirmingContents(client,base=remote,endpoint=owned['endpoint'],
        notebook_uuid=owned['notebook_uuid'],private=private/'bootstrap_confirmation')
    runtime=adapters.runtime(session)
    context=dict(task_id=TASK,owner_thread=OWNER,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=inputs['packet_sha256'])
    write(run/'REMOTE_BINDING.json',dict(context,base=remote))
    def call(code,label):
        result=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=result))
        if any(v.get('output_type')=='error' for v in result):raise RuntimeError(label+' failed')
    def upload(path,name):
        path=Path(path)
        if path.stat().st_size>32768:
            chunks=[]
            for i,offset in enumerate(range(0,path.stat().st_size,32768)):
                chunk=private/('UPLOAD_'+name.replace('/','_')+'_'+str(i));chunk.write_bytes(path.read_bytes()[offset:offset+32768])
                part='UPLOAD_'+name.replace('/','_')+'_'+str(i);upload(chunk,part);chunks.append(part)
            call('from pathlib import Path\nimport hashlib\nb=Path('+repr(remote)+');p=b/'+repr(name)+'\nv=b"".join((b/n).read_bytes() for n in '+repr(chunks)+')\nassert hashlib.sha256(v).hexdigest()=='+repr(sha(path))+'\np.open("xb").write(v)', 'JOIN_'+name.replace('/','_'))
            return
        bootstrap_client.upload(str(path),remote+'/'+name)
        target=private/('READBACK_'+name.replace('/','_'));bootstrap_client.download(remote+'/'+name,str(target))
        if sha(path)!=sha(target):raise ValueError('Bootstrap bytes differ')
    try:
        call('from pathlib import Path\nb=Path('+repr(remote)+');b.mkdir();(b/"private").mkdir(mode=0o700)','CREATE')
        packet_dir=private/'PACKET_UPLOAD';packet=prepare(ROOT/inputs['packet_path'],packet_dir)
        for part in packet['parts']:upload(packet_dir/part['name'],part['name'])
        upload(packet_dir/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
        upload(ROOT/inputs['bootstrap_path'],'bootstrap_packet.py');upload(ROOT/inputs['unpack_path'],'restore_support.py')
        call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b))\nfrom bootstrap_packet import materialize\nfrom restore_support import unpack\np=materialize(b)\nassert p["sha256"]=='+repr(inputs['packet_sha256'])+'\nunpack(b/"SOURCE_PACKET.tar",b/"source",32*1024**2)','RESTORE_SOURCE_ONCE')
        upload(ROOT/inputs['index_path'],'SOURCE_INDEX.json');upload(Path(b['access_path']),'private/access.json')
        cfg=dict(inputs['job_config'],**context,public_ticket_sha256=sha(ticket_path),provider_lease_deadline_epoch=b.get('provider_lease_deadline_epoch'))
        write(private/'JOB_CONFIG.json',cfg);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        exchange=Exchange(b,inputs,run,private,remote,session,client,adapters)
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,epoch=time.time()))
        code='import os,subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');f=(b/"launcher.log").open("xb");p=subprocess.Popen([sys.executable,"-B","-m","research.b1_formal30_20261024.job_launcher","--base",str(b),"--job-sha256",'+repr(sha(private/'JOB_CONFIG.json'))+'],cwd=b/"source",env=dict(os.environ,PYTHONPATH=str(b/"source")),stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        try:call(code,'DISPATCH_ONCE')
        except Exception as error:write(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False))
        number=0;bridge_failed=False
        while True:
            validate_route(b);number+=1;seen={}
            for name in ('FINAL.json','JOB_STARTED.json','JOB_EXIT.json','QUEUE_STATE.json','STATE.json'):
                try:
                    target=private/('OBS_'+str(number)+'_'+name);client.download(remote+'/'+name,str(target));seen[name]=read(target)
                except Exception:pass
            state=seen.get('QUEUE_STATE.json')
            if state is not None and not bridge_failed:
                try:
                    tick_exchange(client,latest,exchange,state)
                except Exception as error:
                    bridge_failed=True;write(run/'CREDENTIAL_BRIDGE_FAILURE.json',dict(error_type=type(error).__name__))
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,epoch=time.time(),worker_failure_inferred=False))
            if all(name in seen for name in ('FINAL.json','JOB_STARTED.json','JOB_EXIT.json')):break
            if (bridge_failed or (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),remote+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Credential boundary; retain original VM until safe closeout')
            adapters.wait(2 if exchange.pending else 15)
        final,started,ended=seen['FINAL.json'],seen['JOB_STARTED.json'],seen['JOB_EXIT.json']
        write(run/'REMOTE_FINAL.json',final)
        failed=final.get('status')=='B1_CLOSED_INCOMPLETE_EVIDENCE'
        ref=accept_failure(final,started,ended,context) if failed else accept(final,started,ended,context)
        target=private/'STUDENT_RESULT.tar'
        with target.open('xb') as stream:count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],stream)
        if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Independent provider result readback differs')
        if failed:validate_failure_archive(target,final['failure_delivery'])
        else:validate_archive(target,final['student_delivery'])
        # Recheck the same original group immediately before granting closeout.
        client.ensure();runtime.stop();runtime=adapters.runtime(latest['session'])
        call('import sys\nfrom pathlib import Path\nassert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(started['boot_id'])+'\nsys.path.insert(0,'+repr(remote+'/source')+')\nfrom research.b1_formal30_20261024.job_launcher import group_members\nassert not group_members('+str(started['process_group'])+')','FINAL_GROUP_CHECK')
        write(run/('FAILURE_ACCEPTANCE.json' if failed else 'STUDENT_ACCEPTANCE.json'),
              dict(context,status='CLOSED_FAILURE_PRESERVED' if failed else 'FIRST_STUDENT_PROVIDER_AND_GROUP_VERIFIED',final=final,provider=ref))
    finally:runtime.stop()


def run(binding_path,ticket_path,only_closeout=False):
    if sys.platform!='win32':raise ValueError('Original Windows host required')
    b,inputs,scope=validate(binding_path,ticket_path,require_access=not only_closeout)
    folder=Path(b['run_dir']);private=Path(b['private_dir']);private.mkdir(parents=True,exist_ok=True);protect(private)
    guard=read(folder/'guard/OWNER.json') if only_closeout else guard_identity(folder)
    if only_closeout and process_observation(guard)['status']!='MATCH':raise ValueError('Original retained guard required')
    previous_path=folder/('FINAL_ACCEPTANCE.json' if (folder/'FINAL_ACCEPTANCE.json').exists() else 'FINAL_FAILURE.json')
    if only_closeout and previous_path.exists():
        previous=read(previous_path)
        if previous.get('release',{}).get('status')=='RELEASE_CONFIRMED' and previous.get('task_id')==TASK:
            write(folder/'GUARD_CLOSEOUT_RESULT.json',dict(status='ORIGINAL_RELEASE_ALREADY_CONFIRMED',release=previous['release']))
            return 0
    adapters=DirectLive(b);adapters.setup(private,closeout_only=only_closeout)
    provider=OfficialProvider(adapters.client,adapters.store);capture=make_capture(private/'SDK_RESPONSES')
    error=None;release=dict(status='RETAINED_UNTIL_CLOSED_EVIDENCE')
    try:
        if not only_closeout:execute(b,inputs,scope,guard,folder,private,provider,capture,adapters,binding_path,ticket_path)
        if (folder/'STUDENT_ACCEPTANCE.json').exists() or (folder/'FAILURE_ACCEPTANCE.json').exists():release=closeout(b,folder,provider,capture,adapters)
        elif not (folder/'INTENT.json').exists():release=dict(status='NO_ASSIGNMENT_REQUEST')
    except BaseException as exc:error=protected_error(private,'CONTROLLER_ERROR',exc)
    final=dict(error=error,release=release,actual_optimizer_updates=read(folder/'REMOTE_FINAL.json').get('actual_formal_updates') if (folder/'REMOTE_FINAL.json').exists() else 'UNKNOWN')
    write(folder/('GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'),final)
    failed=(folder/'FAILURE_ACCEPTANCE.json').exists()
    destination=folder/('FINAL_FAILURE.json' if failed else 'FINAL_ACCEPTANCE.json')
    if release['status']=='RELEASE_CONFIRMED' and error is None and not destination.exists():
        write(destination,dict(read(folder/('FAILURE_ACCEPTANCE.json' if failed else 'STUDENT_ACCEPTANCE.json')),release=release))
    return 0 if not failed and error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2
