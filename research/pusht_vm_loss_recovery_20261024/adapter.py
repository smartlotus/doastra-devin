"""Finite Can five-capsule independent CPU readback with existing lifecycle."""
from pathlib import Path
import sys,time,io,json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(SHARED));sys.path.insert(0,str(HERE))
from binding import read,write,sha,load_module,POLICY
from host_runner import acquire,closeout
from consumer import guard_identity
from contents_readback_v6 import ReadbackLiveV6
from send_diagnostics_v3 import protected_error
from b1_student_observation_v1 import valid_closed

OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf';TASK='ACT-VM-LOSS-STEP250-READBACK-20261024'
SCOPE_PATH='research/pusht_vm_loss_recovery_20261024/SCOPE.json'
SCOPE_SHA=sha(ROOT/SCOPE_PATH)
REQUEST_PATH=SCOPE_PATH;REQUEST_SHA=SCOPE_SHA
PRODUCER_BOOT='e9894a63-1f6f-44a6-9a32-0d8b90b9581d'
DIRECT='reports/branch3_can_r2_20261020/can_gripper_tail_windows_v1/direct_transport_v3.py'
direct=load_module(ROOT/DIRECT,'can_cpu_proven_direct_r6')
def sdk_expiry(binding):
    from datetime import timezone
    from google.oauth2.credentials import Credentials
    credentials=Credentials.from_authorized_user_info(read(binding['sdk_credential_path']))
    if credentials.expiry is None:raise ValueError('Observed SDK expiry required')
    expiry=credentials.expiry
    if expiry.tzinfo is None:expiry=expiry.replace(tzinfo=timezone.utc)
    return expiry.timestamp()

def validate(path,ticket_path=None,root=ROOT,require_access=True):
 root=Path(root).resolve();b=read(path);scope=read(root/SCOPE_PATH)
 from research.pusht_vm_loss_recovery_20261024.cloud_job import validate as check_scope
 check_scope(scope,{'task_id':TASK},'host-preflight',time.time())
 if (b.get('schema')!='doastra.act.loss_readback.host.v1' or b.get('owner_thread')!=OWNER
     or b.get('scientific_task_id')!=TASK or b.get('scope')!=TASK
     or b.get('sdk_request')!=dict(variant='DEFAULT',accelerator='NONE',shape=0)
     or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0
     or b.get('decision_sha256')!=SCOPE_SHA):raise ValueError('Exact independent CPU scope required')
 for name,digest in b['source_sha256'].items():
  q=(root/name).resolve();q.relative_to(root)
  if sha(q)!=digest:raise ValueError('Frozen source changed:'+name)
 for name,digest in scope['original_absence']['evidence_sha256'].items():
  if sha(root/name)!=digest:raise ValueError('Original absence evidence changed')
 for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root)
 if read(root/b['namespace_path'])['line']!='mainline':raise ValueError('Original mainline namespace required')
 if require_access or ticket_path:
  if b.get('status')!='SOURCE_PUBLISHED_READY':raise ValueError('Source publication required')
  ref=b['source_provider_ref']
  if ref['sha256']!=sha(b['source_packet_path']) or ref['bytes']!=Path(b['source_packet_path']).stat().st_size or ref['line']!='mainline':raise ValueError('Original source publication differs')
 if require_access:
  access=read(b['access_path'])
  if set(access)!={'access_token','expires_at_epoch','scopes'} or min(access['expires_at_epoch'],sdk_expiry(b))<=time.time()+900:raise ValueError('Actual credentials margin unavailable')
 if ticket_path:
  expected=dict(status='ACT_VM_LOSS_SINGLE_CAPSULE_CPU_ADMITTED',scope=TASK,owner_thread=OWNER,host_binding_sha256=sha(path),decision_sha256=SCOPE_SHA,hardware='CPU',accelerator='NONE',max_new_assignments=1,replacement_attempts=0,resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
  if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Exact new CPU ticket required')
 return b,scope,scope
class Live(ReadbackLiveV6):
    def __init__(self,binding,root=ROOT):
        import transport
        if binding['network_route']=='FROZEN_EXISTING_LOCAL_PROXY':
            if transport.route()!=binding['expected_proxy_url']:raise ValueError('Frozen existing proxy changed')
        else:
            direct.route()
            from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as proven
            if proven.route() is not None:raise ValueError('Bound direct route changed')
            for name in ('route','plain_session','account','contents','runtime'):setattr(transport,name,getattr(proven,name))
        super().__init__(binding,root)

    def setup(self,private,**kwargs):
        super().setup(private,**kwargs)
        from research.can_readback_20261024.usage_get import install
        counter=[0]
        def event(value):
            counter[0]+=1
            write(Path(self.binding['run_dir'])/('USAGE_GET_'+str(time.time_ns())+'_'+str(counter[0])+'.json'),value)
        install(self.client,self.binding['sdk_credential_path'],event)

def verify_closed_result(b,run,private,adapters,final):
 cloud=final['cloud'];ref=cloud.get('artifact');scope=read(ROOT/SCOPE_PATH)
 if not ref or ref['bytes']>65536 or ref['tier']!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':raise ValueError('Small durable proof missing')
 data=io.BytesIO();n=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],data)
 if n!=ref['bytes']:raise ValueError('Small proof length differs')
 proof=json.loads(data.getvalue())
 if {k:v for k,v in cloud.items() if k!='artifact'}!=proof:raise ValueError('Original result bytes differ')
 if proof['status']!='ACT_ORIGINAL_STEP250_FULL_SHA_PASS_NOT_RESTORED':raise ValueError('Full archive readback not successful')
 audit=proof['audit'];expected=scope['expected']
 if (audit['status']!='ORIGINAL_CAPSULE_FULL_BYTE_SHA_VERIFIED_NOT_RESTORED' or
     any(audit[k]!=scope['reference'][k] for k in ('file_id','bytes','sha256')) or
     audit['metadata_sha256']!=expected['metadata_sha256'] or
     audit['verifier_boot_id']!=proof['verifier']['boot_id'] or
     audit['verifier_boot_id']==PRODUCER_BOOT or
     audit['started_epoch']<=max(scope['original_absence'][k]['epoch'] for k in ('account','uuid')) or
     proof['original_absence']!=scope['original_absence']):raise ValueError('Independent original archive proof differs')
 if any(audit[k]!=0 for k in ('model_loads','optimizer_updates','native_calls','original_objects_written','weight_bytes_landed')):raise ValueError('Forbidden work')
 write(run/'INDEPENDENT_OBJECT_AUDIT.json',dict(status='ORIGINAL_CAPSULE_FULL_BYTE_SHA_VERIFIED_NOT_RESTORED',proof=proof,artifact=ref,small_provider_proof_verified=True))
 return proof
def execute(b,request,scope,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact owned CPU session required')
    base='/content/act_loss_reader_'+owned['notebook_uuid'].replace('-','');client=adapters.contents(session);runtime=adapters.runtime(session)
    context=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],work_unit_id=REQUEST_SHA,unit_manifest_sha256=SCOPE_SHA)
    write(run/'REMOTE_BINDING.json',dict(context,base=base))
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
        if any(x.get('output_type')=='error' for x in outputs):raise RuntimeError(label+' failed; private outputs retained')
    def upload(p,name):
        client.upload(str(p),base+'/'+name);target=private/('READBACK_'+name.replace('/','_'));client.download(base+'/'+name,str(target))
        if sha(p)!=sha(target):raise ValueError('Exact bootstrap bytes differ: '+name)
    try:
        write(run/'INIT_DISPATCH_INTENT.json',dict(context,epoch=time.time()))
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','CREATE')
        for name,p in {'cloud_job.py':HERE/'cloud_job.py','reader.py':HERE/'reader.py','SCOPE.json':ROOT/SCOPE_PATH,'REQUEST.json':ROOT/REQUEST_PATH,'job_launcher.py':HERE/'job_launcher.py',
            'drive_transport.py':ROOT/b['drive_transport_path'],'NAMESPACE.json':ROOT/b['namespace_path'],'private/access.json':Path(b['access_path'])}.items():upload(p,name)
        expiry=min(read(b['access_path'])['expires_at_epoch'],session.token_expires_at.timestamp(),sdk_expiry(b))
        cfg=dict(context,scope_sha256=SCOPE_SHA,producer_boot_id=PRODUCER_BOOT,transport_sha256=b['original_drive_transport_sha256'],remote_sources=b['remote_sources'],actual_access_expiry_epoch=read(b['access_path'])['expires_at_epoch'],actual_runtime_proxy_expiry_epoch=session.token_expires_at.timestamp(),actual_sdk_expiry_epoch=sdk_expiry(b))
        write(private/'JOB_CONFIG.json',cfg);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        code='import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');log=(b/"launcher.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,actual_expiry_epoch=expiry,proxy_TTL_is_not_VMlease=True,optimizer_limit=0,GET_targets=1,epoch=time.time()))
        try:call(code,'DISPATCH')
        except Exception as error:write(run/'DISPATCH_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False))
        number=0;stop_attempted=False
        while True:
            number+=1;seen={};errors=[]
            for name in ('HOST_FINAL.json','HOST_JOB_EXIT.json','STATE.json','HOST_BOOTSTRAP_FAILURE.json'):
                try:
                    p=private/('OBS_'+str(number)+'_'+name);client.download(base+'/'+name,str(p));seen[name]=read(p)
                except Exception as error:errors.append(dict(file=name,error_type=type(error).__name__))
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=errors,worker_failure_inferred=False,epoch=time.time()))
            if 'HOST_BOOTSTRAP_FAILURE.json' in seen:
                failure=seen['HOST_BOOTSTRAP_FAILURE.json']
                if all(failure.get(k)==v for k,v in dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],cloud_child_created=False).items()):
                    write(run/'BOOTSTRAP_FAILURE.json',failure);raise RuntimeError('Default CLI namespace failed before cloud child')
            if 'HOST_FINAL.json' in seen and 'HOST_JOB_EXIT.json' in seen:
                final=seen['HOST_FINAL.json'];ended=seen['HOST_JOB_EXIT.json'];valid_closed(final,ended,context)
                if final['child_exit']!=ended:raise ValueError('Exact closed child receipt differs')
                break
            if not stop_attempted and ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists() or time.time()+900>=expiry):
                stop_attempted=True;p=private/'REMOTE_STOP';p.write_text('ACT loss audit scoped closeout\n')
                try:client.upload(str(p),base+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
                except Exception as error:write(run/'STOP_UPLOAD_UNKNOWN.json',dict(error_type=type(error).__name__,no_PUT_replay=True))
            if time.time()+120>=expiry:raise TimeoutError('Actual credential/proxy cutoff; preserve original UNKNOWN')
            adapters.wait(20)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        release=closeout(b,run,provider,capture,adapters);write(run/'RELEASE_BEFORE_INDEPENDENT_READS.json',release)
        if release['status']!='RELEASE_CONFIRMED':raise RuntimeError('Exact CPU release not confirmed')
        audit=verify_closed_result(b,run,private,adapters,final)
        if ended['exit_code']!=0:raise RuntimeError('Cloud child failed; saved result audited')
        write(run/'CPU_READBACK_ACCEPTANCE.json',dict(status='ACT_SINGLE_OBJECT_VERIFIED_CPU_RELEASED',audit=audit,actual_optimizer_updates=0,verified_capsules=1,engineering_only=True,student='NOT_MEASURED',**context))
    finally:runtime.stop()

class Plan:
 validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error);live_factory=Live
 execute=staticmethod(execute);acceptance_file='CPU_READBACK_ACCEPTANCE.json';success_status='ACT_LOSS_INDEPENDENT_CAPSULE_READBACK_RELEASED'
 @staticmethod
 def observation(inputs):return None
 @staticmethod
 def actual_updates(run):return 0
