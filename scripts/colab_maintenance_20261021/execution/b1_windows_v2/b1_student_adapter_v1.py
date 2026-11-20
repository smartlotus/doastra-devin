"""B1 single development student trace; frozen MIN code is not modified."""
import time
from pathlib import Path
from binding import ROOT,POLICY,read,write,sha
from consumer import guard_identity
from oauth_evidence_v4 import OAuthEvidenceLiveV4
from send_diagnostics_v3 import protected_error
import b1_student_observation_v1 as observation_module
OWNER='01a11e67-45f2-75d1-ac54-8e365ce67942'
TASK='B1-STUDENT-ONE-01'


def validate_psutil_ref(ref):
    expected=dict(file_id='1hm3tt5KPttHoa-iC5S493UAQ-T8z9mkw',bytes=163840,
                  sha256='ebc44f35ac2d8fe05df6cd0aa5d035fb8993a435e0d1632109626f447aec0932')
    if not isinstance(ref,dict) or any(ref.get(k)!=v for k,v in expected.items()):
        raise ValueError('Exact original psutil7.2.2 supplement required')


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();b=read(path)
    if (b.get('schema')!='b1.student.host.v1' or b.get('owner_thread')!=OWNER or b.get('scientific_task_id')!=TASK
            or b.get('scope')!=TASK or b.get('policy_mode')!=POLICY
            or b.get('sdk_request')!={'variant':'GPU','accelerator':'T4','shape':0}
            or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0):raise ValueError('Exact single student scope required')
    if (b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2' or Path(b['canonical_project_root']).resolve()!=root
            or b.get('user_time_cap')!='NO_USER_CAP' or b.get('user_CU_cap')!='NO_USER_CAP'):raise ValueError('Canonical ownership/policy required')
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root)
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root)
        if sha(p)!=digest:raise ValueError('Frozen source differs:'+name)
    ip=(root/b['inputs_path']).resolve();ip.relative_to(root)
    if sha(ip)!=b['inputs_sha256']:raise ValueError('Student inputs changed')
    inputs=read(ip);cp=root/inputs['contract_path']
    if sha(cp)!=inputs['contract_sha256']:raise ValueError('Actual student contract hash differs')
    contract=read(cp)
    if (contract.get('status')!='FROZEN_STUDENT_ONE' or contract.get('root')!=941000 or contract.get('evaluation_optimizer_updates')!=0
            or contract.get('task_id')!=TASK or contract.get('max_controls')!=240 or contract.get('denominator')!=1
            or contract.get('split')!='development' or len(contract.get('checkpoint_sha256',''))!=64):raise ValueError('Frozen root941000 no-optimizer contract required')
    bundle=read(root/inputs['source_bundle_path'])
    if bundle['contract_sha256']!=inputs['contract_sha256'] or any(inputs['student_source'][k]!=bundle[k] for k in ('sha256','bytes')):raise ValueError('Provider source not actual frozen bundle')
    if inputs['model_result']!=contract['result_archive'] or inputs['work_unit_id']!=contract['work_unit_id']:raise ValueError('Fixed model/unit identity differs')
    validate_psutil_ref(inputs.get('native_psutil_supplement'))
    for key in ('work_unit_provider_ref','environment_provider_ref','model_result','student_source','native_environment','native_psutil_supplement'):
        ref=inputs[key]
        if not ref.get('file_id') or type(ref.get('bytes')) is not int or ref['bytes']<=0 or len(ref.get('sha256',''))!=64:raise ValueError('Actual immutable provider reference required:'+key)
    required={'cloud_job.py','job_launcher.py','drive_transport.py','NAMESPACE.json'}
    if set(inputs['remote_configuration']['upload_bootstrap'])!=required:raise ValueError('Exact student bootstrap required')
    for item in inputs['immutable_sources'].values():
        if sha(root/item['path'])!=item['sha256']:raise ValueError('Student bootstrap differs')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or not access['access_token'] or access['expires_at_epoch']<=time.time()+900:raise ValueError('Actual deployment/save credential reserve unavailable')
    if ticket_path:
        expected=dict(status='B1_STUDENT_ONE_ADMITTED',scope=TASK,owner_thread=OWNER,host_binding_sha256=sha(path),
                      student_contract_sha256=inputs['contract_sha256'],inputs_sha256=b['inputs_sha256'],root=941000,
                      hardware='GPU',accelerator='T4',resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact student ticket required')
    return b,inputs,contract


def verify_student(final,contract,contract_sha):
    result=final.get('compute_result',{});episode=result.get('episode_summary',{});calls=result.get('calls',{})
    if (final.get('status')!='STUDENT_TRACE_COMMITTED' or result.get('status')!='STUDENT_TRACE_COMMITTED'
            or result.get('root')!=941000 or result.get('optimizer_updates')!=0 or result.get('actual_optimizer_updates')!=0
            or result.get('opened') is not True or result.get('error') is not None or calls.get('unknown') is not False):
        raise ValueError('Technical failure/UNKNOWN cannot become student trace acceptance')
    if (episode.get('root')!=941000 or episode.get('termination') not in ('SUCCESS','TIMEOUT','POLICY_FAILURE','CONTROL_CAP')
            or type(episode.get('full_success')) is not bool or episode.get('contract_sha256')!=contract_sha
            or episode.get('checkpoint_sha256')!=contract['checkpoint_sha256']):raise ValueError('Known student termination and frozen model required')
    if episode['full_success']!=(episode['termination']=='SUCCESS'):raise ValueError('Success/termination disagreement')
    for name in ('charged','confirmed'):
        counts=calls.get(name,{})
        if set(counts)!=set(contract['caps']) or any(type(n) is not int or n<0 or n>contract['caps'][k] for k,n in counts.items()):raise ValueError('Student call budget differs')
    if any(calls['confirmed'][k]>calls['charged'][k] for k in contract['caps']):raise ValueError('Unreserved student calls')
    return dict(root=941000,denominator=1,actual_optimizer_updates=0,termination=episode['termination'],
                student_success=episode['full_success'],calls=calls)


def execute(b,inputs,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    from host_runner import acquire
    acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    owned=read(run/'BINDING.json');session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact original endpoint/alias differs')
    notebook=owned['notebook_uuid'];base=b['remote_prefix']+'_'+notebook.replace('-','')
    write(run/'REMOTE_BINDING.json',dict(base=base,notebook_uuid=notebook,endpoint=owned['endpoint']))
    client=adapters.contents(session);runtime=adapters.runtime(session)
    write(run/'CREDENTIAL_STATUS.json',dict(actual_drive_access_expiry_epoch=read(b['access_path'])['expires_at_epoch'],
        access_only=True,user_time_cap='NO_USER_CAP'))
    write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,base=base,epoch=time.time()))
    init='from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n'
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60)
        write(private/(label+'_OUTPUTS.json'),dict(endpoint=owned['endpoint'],outputs=outputs))
        if any(o.get('output_type')=='error' for o in outputs):raise RuntimeError(label+' remote error; exact outputs retained privately')
    try:
        call(init,'REMOTE_CREATE')
        for name in inputs['remote_configuration']['upload_bootstrap']:
            source=Path(b['project_root'])/inputs['immutable_sources'][name]['path']
            client.upload(str(source),base+'/'+name)
            target=private/('READBACK_'+name);client.download(base+'/'+name,str(target))
            if sha(target)!=inputs['immutable_sources'][name]['sha256']:raise ValueError('Bootstrap roundtrip differs: '+name)
        client.upload(b['access_path'],base+'/private/access.json')
        target=private/'ACCESS_READBACK.json';client.download(base+'/private/access.json',str(target))
        if sha(target)!=sha(b['access_path']):raise ValueError('Private access roundtrip differs')
        config=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=notebook,
            work_unit=inputs['work_unit_provider_ref'],work_unit_id=inputs['work_unit_id'],
            environment=inputs['environment_provider_ref'],resource_policy_mode=POLICY,
            model_result=inputs['model_result'],student_source=inputs['student_source'],
            student_contract_sha256=inputs['contract_sha256'],native_environment=inputs['native_environment'],
            native_psutil_supplement=inputs['native_psutil_supplement'],
            native_environment_manifest_sha256=inputs['native_environment_manifest_sha256'])
        write(private/'JOB_CONFIG.json',config);client.upload(str(private/'JOB_CONFIG.json'),base+'/JOB_CONFIG.json')
        code=('import subprocess,sys,json\nfrom pathlib import Path\nb=Path('+repr(base)+')\n'
            'out=(b/"launcher_stdout.log").open("xb")\np=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),'
            '"--base",str(b)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)\n'
            'print(json.dumps(dict(pid=p.pid,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())))\n')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,
            optimizer_target=0,student_root=941000,epoch=time.time()))
        try:call(code,'COMPUTE_DISPATCH')
        except Exception as exc:
            # Popen may already have happened. Observe this endpoint without replay.
            write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,
                error_type=type(exc).__name__,epoch=time.time(),reexec=False,new_assignment=False,
                next_action='READ_ORIGINAL_FINAL_EXIT_STATE_AND_PROVIDER_DELIVERY'))
        else:write(run/'COMPUTE_DISPATCH_RETURNED.json',dict(endpoint=owned['endpoint'],epoch=time.time()))
        last=None;round_number=0
        expected=dict(notebook_uuid=notebook,endpoint=owned['endpoint'],work_unit_id=inputs['work_unit_id'],student_contract_sha256=inputs['contract_sha256'])
        while True:
            if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),base+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual credential expiry requires closeout; remote partial UNKNOWN')
            round_number+=1
            def fetch(name):
                target=private/('observe_'+str(round_number)+'_'+name)
                client.download(base+'/'+name,str(target));return read(target)
            value=observation.round_read(fetch,last,expected)
            if value['state'] is not None:last=value['state']
            if value['unavailable'] or value['action']=='CLOSED_WORKER_WITHOUT_RESULT_RECONCILE':
                try:
                    delivered=observation.provider_delivery(adapters.drive,read(Path(b['project_root'])/inputs['immutable_sources']['NAMESPACE.json']['path'])['parent_id'],
                        notebook,owned['endpoint'],inputs['work_unit_id'])
                    if delivered:
                        value.update(final=delivered['final'],job_exit=delivered['job_exit'],action='CLOSED_RESULT_AVAILABLE')
                        write(run/'PROVIDER_FINAL_DELIVERY.json',delivered['delivery_ref'])
                except Exception as error:value['unavailable'].append(dict(name='PROVIDER_FINAL',error_type=type(error).__name__))
                try:
                    present=any(v.endpoint==owned['endpoint'] for v in adapters.client.list_assignments())
                    if not present:
                        write(run/('ENDPOINT_ABSENT_'+str(round_number)+'.json'),dict(endpoint=owned['endpoint'],
                            actual_optimizer_updates='UNKNOWN_RECONCILE_DURABLE_RECEIPTS',epoch=time.time()))
                        if value['action']!='CLOSED_RESULT_AVAILABLE':raise LookupError('Exact endpoint absent; no compute replay')
                except LookupError:raise
                except Exception as error:value['unavailable'].append(dict(name='INVENTORY',error_type=type(error).__name__))
            write(run/('OBSERVATION_'+str(round_number)+'.json'),dict(observation=value,last_confirmed_state=last,
                epoch=time.time(),worker_failure_inferred=False,control_action='NONE'))
            if value['action']=='CLOSED_RESULT_AVAILABLE':break
            adapters.wait(min(60,15+round_number*5))
        final=value['final'];ended=value['job_exit'];observation.valid_closed(final,ended,expected)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        if ended['exit_code']!=0 or final['status']!='STUDENT_TRACE_COMMITTED':
            raise RuntimeError('Original B1 compute/persistence failed; inspect actual receipts')
        actual=verify_student(final,contract,inputs['contract_sha256'])
        ref=final['artifact'];target=private/'STUDENT_ARTIFACT.tar.gz'
        with target.open('xb') as stream:
            count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],stream)
        if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Student artifact full bytes differ')
        write(run/'STUDENT_ACCEPTANCE.json',dict(status='STUDENT_TRACE_SAVED_RELEASE_PENDING_RAW_AUDIT',
            **actual,independent_provider_full_SHA256_readback=True,artifact=ref,local_artifact=str(target),
            raw_behavior_audit='PENDING_ORIGINAL_B1_OWNER',endpoint=owned['endpoint'],notebook_uuid=notebook))
    finally:runtime.stop()

class Plan:
    validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error)
    live_factory=OAuthEvidenceLiveV4;execute=staticmethod(execute)
    acceptance_file='STUDENT_ACCEPTANCE.json';success_status='STUDENT_TRACE_SAVED_RELEASED_PENDING_RAW_AUDIT'
    @staticmethod
    def observation(inputs):return observation_module
    @staticmethod
    def actual_updates(run):
        p=run/'REMOTE_FINAL.json'
        return read(p).get('compute_result',{}).get('actual_optimizer_updates','UNKNOWN') if p.exists() else 'UNKNOWN_NO_CLOSED_RECEIPT'
