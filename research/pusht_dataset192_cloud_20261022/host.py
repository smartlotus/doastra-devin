"""Exact-owned CPU DATA192 host; no collection/model/training operations."""
from pathlib import Path
import io,json,sys,time
ROOT=Path(__file__).resolve().parents[2]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(SHARED))
from binding import read,write,sha,POLICY,load_module
from host_runner import acquire,closeout
from consumer import guard_identity
from contents_readback_v6 import ReadbackLiveV6
from send_diagnostics_v3 import protected_error
from b1_student_observation_v1 import valid_closed

TASK='DATA192-CPU-EXPORT-01'
OWNER='01a1425a-d16e-7612-a366-4d9ce6d6d060'

def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();b=read(path)
    if (b.get('schema')!='data192.cpu.host.v1' or b.get('scope')!=TASK or b.get('scientific_task_id')!=TASK
            or b.get('owner_thread')!=OWNER or b.get('sdk_request')!={'variant':'DEFAULT','accelerator':'NONE','shape':0}
            or b.get('policy_mode')!=POLICY or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0):raise ValueError('Exact DATA192 CPU scope required')
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root)
        if sha(p)!=digest:raise ValueError('Frozen host/science source differs:'+name)
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root)
    if sha(root/b['source_packet_path'])!=b['source_packet_sha256']:raise ValueError('Exact prepared source packet required')
    if b['job_config']['raw_download_bytes']!=2495887360:raise ValueError('Fixed96 archive byte set differs')
    if read(root/b['namespace_path'])['line']!='mainline':raise ValueError('Mainline namespace required')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or not access['access_token'] or access['expires_at_epoch']<=time.time()+2700:raise ValueError('Actual initial2700s export access reserve required')
    if ticket_path:
        expected=dict(status='DATA192_CPU_EXPORT_ADMITTED',scope=TASK,owner_thread=OWNER,host_binding_sha256=sha(path),
            source_packet_sha256=b['source_packet_sha256'],pool_contract_id=b['job_config']['pool_contract_id'],
            collection_contract_id=b['job_config']['collection_contract_id'],hardware='CPU',accelerator='NONE',
            resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('New exact DATA192 ticket required; never oldDATA32')
    return b,b['job_config'],b['job_config']

def provider_delivery(drive,b,context):
    generation='data192-'+context['notebook_uuid'][:8]+'-final';parent=read(ROOT/b['namespace_path'])['parent_id']
    response=drive.request('GET','https://www.googleapis.com/drive/v3/files',params={'q':"'"+parent+"' in parents and trashed=false and name contains '"+generation+"-'",'fields':'files(id,name,size,appProperties),nextPageToken','pageSize':10})
    try:result=response.json()
    finally:response.close()
    rows=[v for v in result.get('files',[]) if v.get('name','').startswith(generation+'-') and v.get('appProperties',{}).get('doastra_line')=='mainline']
    if result.get('nextPageToken') or len(rows)>1:raise ValueError('Ambiguous final delivery')
    if not rows:return None
    item=rows[0];size=int(item['size']);digest=item['appProperties']['sha256']
    if not 0<size<=256*1024 or not item['name'].endswith('-'+digest):raise ValueError('Tiny final delivery identity differs')
    stream=io.BytesIO();drive.verify_bytes(item['id'],digest,size,stream);value=json.loads(stream.getvalue())
    valid_closed(value['final'],value['job_exit'],context);return value

def accept(final,config):
    compute=final.get('compute_result',{});receipt=compute.get('receipt',{})
    if (final.get('status')!='DATA192_PORTABLE_PROVIDER_COMMITTED' or final.get('raw_archives_verified')!=96
            or compute.get('status')!='REAL_EXPORTED_DATA_RELOCATED_READER_STATS_SOURCE_PASS'
            or compute.get('relocated_reader_episodes')!=96 or compute.get('first_and_last_anchors_checked')!=192
            or receipt.get('status')!='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS'
            or receipt.get('selected')!=96 or receipt.get('base')!=24 or receipt.get('registered')!=192
            or receipt.get('pool_contract_id')!=config['pool_contract_id'] or receipt.get('collection_contract_id')!=config['collection_contract_id']):raise ValueError('Actual data export/relocated-reader admission incomplete')
    if any(final.get(k)!=0 for k in ('actual_native_calls','actual_model_calls','actual_training_updates')):raise ValueError('CPU export scope violated')
    ref=final['artifact']
    if ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':raise ValueError('Full provider data commit missing')
    return receipt

def execute(b,inputs,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate);session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Owned DATA192 session differs')
    base='/content/data192_'+owned['notebook_uuid'].replace('-','');client=adapters.contents(session);runtime=adapters.runtime(session)
    context=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=b['source_packet_sha256'],pool_contract_id=inputs['pool_contract_id'],collection_contract_id=inputs['collection_contract_id'])
    write(run/'REMOTE_BINDING.json',dict(context,base=base))
    def call(code,label):
        values=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=values))
        if any(v.get('output_type')=='error' for v in values):raise RuntimeError(label+' failed; private outputs retained')
    def upload(path,name):
        client.upload(str(path),base+'/'+name);target=private/('READBACK_'+name.replace('/','_'));client.download(base+'/'+name,str(target))
        if sha(path)!=sha(target):raise ValueError('Full bootstrap byte readback differs')
    try:
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','REMOTE_CREATE')
        for name,relative in b['bootstrap'].items():upload(ROOT/relative,name)
        upload(ROOT/b['source_packet_path'],'SOURCE_PACKET.tar');upload(Path(b['access_path']),'private/access.json')
        config=dict(inputs);config.update(context);write(private/'JOB_CONFIG.json',config);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,raw_archive_limit=96,native=0,model=0,training=0))
        code='import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        try:call(code,'CPU_EXPORT_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
        n=0
        while True:
            n+=1;seen={};errors=[]
            for name in ('FINAL.json','JOB_EXIT.json','STATE.json'):
                try:
                    target=private/('OBS_'+str(n)+'_'+name);client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:errors.append(dict(name=name,error_type=type(exc).__name__))
            final=seen.get('FINAL.json');ended=seen.get('JOB_EXIT.json')
            if not(final and ended):
                try:
                    delivered=provider_delivery(adapters.drive,b,context)
                    if delivered:final=delivered['final'];ended=delivered['job_exit']
                except Exception as exc:errors.append(dict(name='PROVIDER_FINAL',error_type=type(exc).__name__))
            write(run/('OBSERVATION_'+str(n)+'.json'),dict(files=seen,unavailable=errors,worker_failure_inferred=False))
            if final and ended:valid_closed(final,ended,context);break
            if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),base+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            if time.time()+120>=read(b['access_path'])['expires_at_epoch']:raise TimeoutError('Actual access ending; preserve original partial state')
            adapters.wait(15)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        if ended['exit_code']!=0:raise RuntimeError('CPU child failed; original result preserved')
        receipt=accept(final,inputs)
        released=closeout(b,run,provider,capture,adapters);write(run/'RELEASE_BEFORE_FULL_READBACK.json',released)
        if released['status']!='RELEASE_CONFIRMED':raise RuntimeError('Exact CPU release unconfirmed')
        ref=final['artifact'];count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
        if count!=ref['bytes']:raise ValueError('Independent portable data full readback differs')
        write(run/'DATA192_ACCEPTANCE.json',dict(status='DATA192_PORTABLE_SAVED_RELEASE_PENDING',admission=receipt,
            artifact=ref,independent_full_provider_readback=True,actual_optimizer_updates=0,actual_native_calls=0,actual_model_calls=0,**context))
    finally:runtime.stop()

class Plan:
    validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error)
    live_factory=ReadbackLiveV6;execute=staticmethod(execute);acceptance_file='DATA192_ACCEPTANCE.json'
    success_status='DATA192_PORTABLE_ADMITTED_SAVED_READBACK_RELEASED'
    @staticmethod
    def observation(inputs):return None
    @staticmethod
    def actual_updates(run):return 0
