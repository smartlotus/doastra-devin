"""One CPU NEXT20 queue; original owner supplies the frozen scientific inputs."""
from pathlib import Path
import time
from binding import ROOT,POLICY,read,write,sha
from consumer import guard_identity
from host_runner import acquire
from oauth_evidence_v4 import OAuthEvidenceLiveV4
from send_diagnostics_v3 import protected_error
from b1_next20_exchange_v1 import Exchange
from b1_student_observation_v1 import valid_closed

TASK='B1-FRESH-NEXT20-01'
OWNER='01a11e67-45f2-75d1-ac54-8e365ce67942'

def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root);b=read(path)
    if (b.get('schema')!='b1.next20.host.v1' or b.get('scope')!=TASK or b.get('scientific_task_id')!=TASK
            or b.get('owner_thread')!=OWNER or b.get('sdk_request')!={'variant':'DEFAULT','accelerator':'NONE','shape':0}
            or b.get('policy_mode')!=POLICY or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0):
        raise ValueError('Exact independent CPU NEXT20 binding required')
    if b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2' or Path(b['canonical_project_root']).resolve()!=root.resolve():raise ValueError('Canonical ownership required')
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root.resolve())
        if sha(p)!=digest:raise ValueError('Frozen NEXT20 source differs:'+name)
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root.resolve())
    if sha(root/b['inputs_path'])!=b['inputs_sha256']:raise ValueError('Actual input index differs')
    inputs=read(root/b['inputs_path']);scope=read(root/inputs['scope_path'])
    if sha(root/inputs['scope_path'])!=inputs['scope_sha256']:raise ValueError('Actual approved scope differs')
    if (scope['task_id']!=TASK or scope['batch_candidates']!=list(range(944035,944055))
            or scope['batch_attempt_limit']!=20 or scope['maximum_total_original_attempts']!=133):raise ValueError('Exact20/original133 scope required')
    if sha(root/inputs['source_contract_path'])!=inputs['job_config']['source_contract_sha256']:raise ValueError('Actual source contract differs')
    if set(inputs['bootstrap'])!={'cloud_job.py','job_launcher.py','drive_transport.py','NAMESPACE.json'}:raise ValueError('Exact four bootstrap sources required')
    for item in list(inputs['bootstrap'].values())+list(inputs['t1_sources'].values()):
        if sha(root/item['path'])!=item['sha256']:raise ValueError('Pinned bootstrap/T1 source differs')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+1290:raise ValueError('Actual credential1290s pre-unit reserve unavailable')
    if ticket_path:
        expected=dict(status='B1_NEXT20_CPU_ADMITTED',scope=TASK,owner_thread=OWNER,host_binding_sha256=sha(path),
            inputs_sha256=b['inputs_sha256'],scope_sha256=inputs['scope_sha256'],hardware='CPU',accelerator='NONE',
            resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',max_new_assignments=1,replacement_attempts=0)
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact NEXT20 CPU ticket required')
    return b,inputs,scope

def verify_queue(final,scope,prior):
    state=final['compute_result'];rows=state['rows'];ids=[r['root'] for r in rows]
    if ids!=list(range(944000,944133)):raise ValueError('Whole original133 denominator required')
    before={r['root']:r for r in prior['rows']};new=state['new_roots_opened']
    if new!=scope['batch_candidates'][:len(new)] or len(new)>20:raise ValueError('Only ascending prefix of20 roots may open')
    for row in rows:
        if row['root'] not in new and row!=before[row['root']]:raise ValueError('Unopened or historical root disposition changed')
    if final['status'] not in ('BATCH20_COMPLETE','SAFE_BOUNDARY_STOP','USER_STOP_AT_BOUNDARY','TECHNICAL_STOP_NO_REPLAY'):raise ValueError('Unknown queue terminal schema')
    if state['root_denominator']!=133 or state['optimizer_updates']!=0 or state['model_calls']!=0:raise ValueError('Expert-only denominator/counters differ')
    if state['prior_charged_calls']!=prior['calls_charged']:raise ValueError('Prior call charges changed')
    if final['status']=='BATCH20_COMPLETE' and (len(new)!=20 or state.get('opened_root') is not None):raise ValueError('Complete batch must have20 closed attempts')
    counts=state['calls_charged']
    for key,value in counts.items():
        if type(value) is not int or value<prior['calls_charged'].get(key,0) or value>scope['cumulative_prior_plus_batch_ceiling'][key]:raise ValueError('Cumulative native ceiling differs')
    if counts.get('optimizer_updates')!=0 or counts.get('neural_policy_allocations')!=0:raise ValueError('CPU expertcollection must not train/load neural policy')
    return dict(queue_outcome=final['status'],new_attempt_ids=new,total_original_denominator=133,
                actual_optimizer_updates=0,raw_native_admission='ORIGINAL_B1_OWNER',opened_root=state.get('opened_root'))

def execute(b,inputs,scope,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Owned CPU session differs')
    base='/content/b1_next20_'+owned['notebook_uuid'].replace('-','');client=adapters.contents(session);runtime=adapters.runtime(session)
    context=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_contract_sha256=inputs['job_config']['source_contract_sha256'])
    write(run/'REMOTE_BINDING.json',dict(context,base=base))
    def call(code,label):
        result=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=result))
        if any(r.get('output_type')=='error' for r in result):raise RuntimeError(label+' failed; private outputs retained')
    def upload(path,name):
        client.upload(str(path),base+'/'+name);target=private/('READBACK_'+name.replace('/','_'))
        client.download(base+'/'+name,str(target))
        if sha(path)!=sha(target):raise ValueError('Exact bootstrap byte readback differs:'+name)
    try:
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','REMOTE_CREATE')
        for name,item in inputs['bootstrap'].items():upload(ROOT/item['path'],name)
        upload(Path(b['access_path']),'private/access.json')
        config=dict(inputs['job_config']);config.update(context,public_ticket_sha256=sha(ticket_path),provider_lease_deadline_epoch=b.get('provider_lease_deadline_epoch'))
        write(private/'JOB_CONFIG.json',config);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        exchange=Exchange(b,inputs,run,private,base,session,client,adapters)
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,max_new_roots=20,actual_optimizer_updates=0,epoch=time.time()))
        code='import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');f=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),"--base",str(b)],cwd=b,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        try:call(code,'QUEUE_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
        number=0;bridge_failed=False
        while True:
            number+=1;seen={};unavailable=[]
            for name in ('FINAL.json','JOB_EXIT.json','QUEUE_STATE.json'):
                try:
                    target=private/('OBS_'+str(number)+'_'+name);client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:unavailable.append(dict(name=name,error_type=type(exc).__name__))
            if seen.get('QUEUE_STATE.json') is not None and not bridge_failed:
                try:exchange.tick(seen['QUEUE_STATE.json'])
                except Exception as exc:
                    bridge_failed=True;write(run/'CREDENTIAL_BRIDGE_FAILURE.json',dict(protected_error(private,'CREDENTIAL_BRIDGE',exc),no_retry=True))
            final=seen.get('FINAL.json');ended=seen.get('JOB_EXIT.json')
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=unavailable,worker_failure_inferred=False,epoch=time.time()))
            if final and ended:
                valid_closed(final,ended,context);break
            if (bridge_failed or (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),base+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual active credential save/release boundary; preserve UNKNOWN')
            adapters.wait(2 if exchange.pending or seen.get('QUEUE_STATE.json',{}).get('stage')=='NEED_CREDENTIAL' else 15)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        if ended['exit_code']!=0:raise RuntimeError('Queue controller closed with error; preserve original result')
        audit=verify_queue(final,scope,read(ROOT/inputs['initial_ledger_path']))
        state=final['compute_result']
        if state.get('provider_write_pending') or not final.get('artifact') or not state.get('final_state'):
            raise RuntimeError('Original pending provider write must reconcile; not host persistence PASS')
        for ref in (final['artifact'],state['final_state']):
            if adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])!=ref['bytes']:raise ValueError('Full provider state readback differs')
        write(run/'NEXT20_ACCEPTANCE.json',dict(audit,artifact=final['artifact'],final_state_provider=state['final_state'],
              provider_state_verified=True,native_success_count='NOT_INFERRED_HOST_ONLY',**context))
    finally:runtime.stop()

class Plan:
    validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error)
    live_factory=OAuthEvidenceLiveV4;execute=staticmethod(execute);acceptance_file='NEXT20_ACCEPTANCE.json'
    success_status='B1_NEXT20_PROVIDER_STATE_SAVED_RELEASED'
    @staticmethod
    def observation(inputs):return None
    @staticmethod
    def actual_updates(run):return 0 if (run/'REMOTE_FINAL.json').exists() else 'UNKNOWN_NO_CLOSED_RECEIPT'
