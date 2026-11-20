"""Next paired B1 model host; release requires independent output bytes and original group closure."""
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
from research.b1_remaining_20261024.admission import validate
from research.b1_remaining_20261024.readback import accept,validate_archive

TASK='B1-NEXT-PAIRED120-20261024'
ALLOCATION_SCOPE='B1-NEXT-PAIRED120-20261024'
OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf'
LEDGER='webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'


def lifecycle_binding(binding):
    """Separate a new allocation budget from unchanged scientific computation."""
    return dict(binding,scientific_task_id=binding.get('allocation_scope',binding['scientific_task_id']))


def bootstrap_closed_without_compute(folder):
    """Only called after execute has closed its original kernel client."""
    folder=Path(folder)
    if not (folder/'BINDING.json').exists() or (folder/'COMPUTE_DISPATCH_INTENT.json').exists():return False
    if not (folder/'SOURCE_RESTORE_DISPATCH_INTENT.json').exists():return True
    receipt=folder/'SOURCE_RESTORE_EXIT.json'
    return receipt.exists() and read(receipt).get('child_closed') is True


def require_no_bootstrap_stop(folder):
    folder=Path(folder)
    if (folder/'STOP').exists() or (folder/'guard/GUARD_STOP_REQUEST.json').exists():
        raise RuntimeError('STOP before scientific dispatch')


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


def require_group_confirmation(outputs):
    marker='B1_NEXT_ORIGINAL_GROUP_EMPTY'
    if (any(v.get('output_type')=='error' for v in outputs)
            or not any(marker in v.get('text','') for v in outputs)):
        raise ValueError('Actual original cloud group closure not confirmed')


def execute(b,inputs,scope,guard,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(lifecycle_binding(b),guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact assigned session required')
    remote='/content/b1_next120_'+owned['notebook_uuid'].replace('-','')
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
        return result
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
        if b.get('source_delivery')=='PUBLISHED_DRIVE_RANGE_GET':
            upload(ROOT/'research/b1_remaining_20261024/source_download.py','source_download.py')
            upload(Path(b['access_path']),'private/access.json')
            ref=read(ROOT/inputs['source_publication_path'])['provider_receipt']
            write(private/'SOURCE_PROVIDER.json',ref);upload(private/'SOURCE_PROVIDER.json','SOURCE_PROVIDER.json')
            upload(ROOT/inputs['unpack_path'],'restore_support.py')
            require_no_bootstrap_stop(run)
            write(run/'SOURCE_RESTORE_DISPATCH_INTENT.json',dict(context,epoch=time.time(),maximum_dispatches=1))
            try:
                call('import sys,subprocess\nfrom pathlib import Path\nb=Path('+repr(remote)+');log=(b/"source_supervisor.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"source_download.py"),str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)','RESTORE_PUBLISHED_SOURCE_ONCE')
            except Exception as error:
                write(run/'SOURCE_RESTORE_DISPATCH_UNKNOWN.json',dict(error_type=type(error).__name__,redispatch=False))
            deadline=time.monotonic()+360;number=0
            while True:
                number+=1;target=private/('SOURCE_RESTORE_OBS_'+str(number)+'.json')
                if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'SOURCE_STOP_UPLOADED.json').exists():
                    (private/'SOURCE_STOP').touch();client.upload(str(private/'SOURCE_STOP'),remote+'/STOP')
                    write(run/'SOURCE_STOP_UPLOADED.json',dict(epoch=time.time()))
                try:client.download(remote+'/SOURCE_RESTORE_EXIT.json',str(target))
                except Exception:
                    if time.monotonic()>=deadline:raise RuntimeError('Source restore outcome unknown; no redispatch or compute')
                    adapters.wait(5);continue
                result=read(target);write(run/'SOURCE_RESTORE_EXIT.json',result)
                if (result.get('status')!='SOURCE_READY' or result.get('child_closed') is not True
                        or result.get('sha256')!=inputs['packet_sha256']):
                    raise ValueError('Original source restore did not close successfully')
                break
        else:
            packet_dir=private/'PACKET_UPLOAD';packet=prepare(ROOT/inputs['packet_path'],packet_dir)
            for part in packet['parts']:upload(packet_dir/part['name'],part['name'])
            upload(packet_dir/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
            upload(ROOT/inputs['bootstrap_path'],'bootstrap_packet.py');upload(ROOT/inputs['unpack_path'],'restore_support.py')
            call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b))\nfrom bootstrap_packet import materialize\nfrom restore_support import unpack\np=materialize(b)\nassert p["sha256"]=='+repr(inputs['packet_sha256'])+'\nunpack(b/"SOURCE_PACKET.tar",b/"source",32*1024**2)','RESTORE_SOURCE_ONCE')
            upload(Path(b['access_path']),'private/access.json')
        require_no_bootstrap_stop(run)
        upload(ROOT/inputs['index_path'],'SOURCE_INDEX.json')
        cfg=dict(inputs['job_config'],**context,public_ticket_sha256=sha(ticket_path),provider_lease_deadline_epoch=b.get('provider_lease_deadline_epoch'))
        write(private/'JOB_CONFIG.json',cfg);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        exchange=Exchange(b,inputs,run,private,remote,session,client,adapters)
        require_no_bootstrap_stop(run)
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
        target=private/'TRAINING_OUTPUTS.tar'
        with target.open('xb') as stream:count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],stream)
        if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Independent provider result readback differs')
        if failed:validate_failure_archive(target,final['failure_delivery'])
        else:validate_archive(target,final['training_delivery'])
        # Recheck the same original group immediately before granting closeout.
        runtime.stop()
        original_proxy(adapters.client,owned,b,make_contents)
        runtime=adapters.runtime(latest['session'])
        outputs=call('import sys\nfrom pathlib import Path\nassert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(started['boot_id'])+'\nsys.path.insert(0,'+repr(remote+'/source')+')\nfrom research.b1_formal30_20261024.job_launcher import group_members\nassert not group_members('+str(started['process_group'])+')\nprint("B1_NEXT_ORIGINAL_GROUP_EMPTY")','FINAL_GROUP_CHECK')
        require_group_confirmation(outputs)
        write(run/('FAILURE_ACCEPTANCE.json' if failed else 'TRAINING_ACCEPTANCE.json'),
              dict(context,status='CLOSED_FAILURE_PRESERVED' if failed else 'NEXT_MODEL_PROVIDER_AND_GROUP_VERIFIED',final=final,provider=ref))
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
        if (folder/'TRAINING_ACCEPTANCE.json').exists() or (folder/'FAILURE_ACCEPTANCE.json').exists():release=closeout(lifecycle_binding(b),folder,provider,capture,adapters)
        elif not (folder/'INTENT.json').exists():release=dict(status='NO_ASSIGNMENT_REQUEST')
    except BaseException as exc:
        error=protected_error(private,'CONTROLLER_ERROR',exc)
        if bootstrap_closed_without_compute(folder):
            try:
                release=closeout(lifecycle_binding(b),folder,provider,capture,adapters)
                write(folder/'BOOTSTRAP_FAILURE_CLOSEOUT.json',dict(release=release,model_calls=0,
                    reason='Closed source preparation; no compute dispatch intent',epoch=time.time()))
            except Exception as cleanup:
                release=dict(status='RELEASE_UNKNOWN',error_type=type(cleanup).__name__)
    final=dict(error=error,release=release,actual_optimizer_updates=read(folder/'REMOTE_FINAL.json').get('actual_formal_updates') if (folder/'REMOTE_FINAL.json').exists() else 'UNKNOWN')
    write(folder/('GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'),final)
    failed=(folder/'FAILURE_ACCEPTANCE.json').exists()
    destination=folder/('FINAL_FAILURE.json' if failed else 'FINAL_ACCEPTANCE.json')
    if release['status']=='RELEASE_CONFIRMED' and error is None and not destination.exists():
        write(destination,dict(read(folder/('FAILURE_ACCEPTANCE.json' if failed else 'TRAINING_ACCEPTANCE.json')),release=release))
    return 0 if not failed and error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2
