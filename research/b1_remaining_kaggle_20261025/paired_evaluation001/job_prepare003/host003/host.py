"""New-task Colab host; reuse original provider ownership and T1 observer."""
import argparse,json,sys,time,tarfile
from pathlib import Path,PurePosixPath
from research.b1_formal30_20261024 import host as old

ROOT=Path(__file__).resolve().parents[5]
TASK='B1-PAIRED-EVAL-20261027'
read,write,sha=old.read,old.write,old.sha

def validate(binding_path,ticket_path=None,require_access=True):
 b=read(binding_path);inputs=read(ROOT/b['inputs_path'])
 expected=dict(schema='b1.paired-evaluation.host003.v1',scientific_task_id=TASK,scope=TASK,
  sdk_request=dict(variant='GPU',accelerator='T4',shape=0),max_new_assignments=1,replacement_attempts=0,
  policy_mode=old.POLICY,ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2')
 if any(b.get(k)!=v for k,v in expected.items()):raise ValueError('Exact new task host binding required')
 if Path(b['canonical_project_root']).resolve()!=ROOT or not b['owner_thread']:raise ValueError('Root/owner differs')
 old.validate_route(b)
 for key in ('run_dir','private_dir','access_path','sdk_credential_path'):
  Path(b[key]).resolve().relative_to(ROOT)
 for path,digest in b['source_sha256'].items():
  target=(ROOT/path).resolve();target.relative_to(ROOT)
  if sha(target)!=digest:raise ValueError('New host source differs')
 if sha(ROOT/b['inputs_path'])!=b['inputs_sha256']:raise ValueError('Actual inputs differ')
 for pathkey,hashkey in [('source_packet_path','source_packet_sha256'),('source_index_path','source_index_sha256')]:
  if sha(ROOT/inputs[pathkey])!=inputs[hashkey]:raise ValueError('Source bootstrap differs')
 if inputs['provider_binding']['task_id']!=TASK or inputs['provider_binding']['owner_thread']!=b['owner_thread']:
  raise ValueError('Prospective deployment task/owner differs')
 ref=inputs['packet_provider']
 if (ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')
  or ref.get('sha256')!=inputs['packet_archive_sha256'] or ref.get('bytes')!=inputs['packet_archive_bytes']
  or ref.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh' or ref.get('line')!='b1'):
  raise ValueError('Actual packet publication/full readback required before allocation')
 if inputs['provider_seconds']!=33950 or inputs['setup_seconds']!=1800:raise ValueError('Frozen new-task budget differs')
 if require_access and read(b['access_path'])['expires_at_epoch']<=time.time()+1290:raise ValueError('Actual starting access reserve missing')
 if ticket_path:
  t=read(ticket_path)
  for k,v in dict(status='B1_PAIRED_DEVELOPMENT119_GPU_ADMITTED',scope=TASK,owner_thread=b['owner_thread'],
   host_binding_sha256=sha(binding_path),inputs_sha256=b['inputs_sha256'],max_new_assignments=1,replacement_attempts=0).items():
   if t.get(k)!=v:raise ValueError('Exact root-owned public admission required')
  ledger=read(ROOT/old.LEDGER)
  rows=[v for v in ledger['reservations'] if v.get('ticket_sha256')==sha(ticket_path)]
  if ledger.get('coordinator_thread')!=b['owner_thread'] or len(rows)!=1 or rows[0].get('host_binding_sha256')!=sha(binding_path):
   raise ValueError('Actual original resource ledger reservation required')
 return b,inputs,None

def accept(final,started,ended,context):
 if any(final.get(k)!=v for k,v in context.items()):raise ValueError('Whole-job identity differs')
 owner={k:v for k,v in started.items() if k!='process_group'}
 if (final.get('child_owner')!=started or final.get('child_exit')!=ended or ended.get('child')!=owner
  or ended.get('stdout_closed') is not True or ended.get('process_group_empty') is not True
  or ended.get('owned_descendants_empty') is not True):raise ValueError('Exact outer child closure required')
 ref=final.get('provider')
 if (final.get('status') not in ('B1_EVALUATION_CLOSED_PROVIDER_RESULT','B1_EVALUATION_CLOSED_PROVIDER_FAILURE') or not ref
  or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')
  or ref.get('parent_id')!='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh' or ref.get('line')!='b1'
  or type(ref.get('bytes')) is not int or not 0<ref['bytes']<=32*1024**3):raise ValueError('Actual durable whole-job output required')
 return ref

def validate_archive(path,index_sha,final=None):
 with tarfile.open(path) as t:
  members=t.getmembers();names=[m.name for m in members]
  if len(set(names))!=len(names):raise ValueError('Duplicate archive members')
  for m in members:
   p=PurePosixPath(m.name)
   if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:raise ValueError('Unsafe archive member')
  if final and final['status']=='B1_EVALUATION_CLOSED_PROVIDER_FAILURE':
   failure=json.load(t.extractfile('CLOSED_FAILURE.json'))
   if (failure['packet_index_sha256']!=index_sha or failure['child_owner']!=final['child_owner']
    or failure['child_exit']!=final['child_exit'] or any(failure[k]!=final[k] for k in ('task_id','owner_thread','endpoint'))):raise ValueError('Closed failure archive identity differs')
   return dict(status='CLOSED_FAILURE_PRESERVED_NO_REPLAY',scientific_outcomes='NOT_INFERRED')
  job=json.load(t.extractfile('JOB.json'));finish=json.load(t.extractfile('JOB_FINISHED.json'))
  registration=json.load(t.extractfile('REGISTRATION.json'))
  from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.evaluation_job import validate_job
  validate_job(job,registration)
  inventory=json.load(t.extractfile('ALL360_OUTCOMES.json'))
  if (job['preparation_entry']['packet_index_sha256']!=index_sha or job['phase']!='development'
   or job['matrix_blueprint']['budget']['max_new_cases']!=119
   or finish['job_id']!=job['job_id'] or len(inventory['cells'])!=360 or inventory['confirmation_opened'] is not False):
   raise ValueError('Bound job/result scope differs')
  for key,case in job['matrix_blueprint']['cases'].items():
   actual=inventory['cells'][key]
   if case['phase']=='confirmation' and (actual['started'] or actual['state']!='CONFIRMATION_CLOSED_NOT_RUN'):raise ValueError('Confirmation opened')
   if key=='dose30_seed886101_root941001' and actual['started']:raise ValueError('Historical replay')
  if sum(row['started'] for row in inventory['cells'].values())>119:raise ValueError('Attempt count exceeds new119')
  return dict(job_id=job['job_id'],job_status=finish['status'],entry_error=finish['error'],cells=inventory['cells'])

def execute(b,inputs,guard,run,private,provider,capture,adapters,binding_path,ticket_path):
 owned=old.acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
 session=adapters.store.get(b['alias'])
 if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact assigned session required')
 remote='/content/b1_eval003_'+owned['notebook_uuid'].replace('-','');latest={'session':session}
 def contents(fresh):latest['session']=fresh;return adapters.contents(fresh)
 client=old.RefreshingContents(adapters.contents(session),session.token_expires_at.timestamp(),owned['endpoint'],
  lambda:old.original_proxy(adapters.client,owned,b,contents),lambda v:write(run/('PROXY_REFRESH_'+str(v['generation'])+'.json'),v))
 runtime=adapters.runtime(session)
 context=dict(task_id=TASK,owner_thread=b['owner_thread'],endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=inputs['source_packet_sha256'])
 write(run/'REMOTE_BINDING.json',dict(context,base=remote))
 def call(code,label):
  outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
  if any(v.get('output_type')=='error' for v in outputs):raise RuntimeError(label+' failed')
 def upload(path,name):
  client.upload(str(path),remote+'/'+name);target=private/('READBACK_'+name.replace('/','_'))
  client.download(remote+'/'+name,str(target))
  if sha(path)!=sha(target):raise ValueError('Bootstrap readback differs')
 try:
  began=owned['requested_epoch'];deadline=began+33950
  # Actual observed provider cap, if supplied, may only shorten this task.
  if b.get('provider_lease_deadline_epoch') is not None:deadline=min(deadline,b['provider_lease_deadline_epoch'])
  if deadline-began<33950:raise ValueError('Observed provider cap cannot fit unchanged33950 task')
  call('from pathlib import Path\nb=Path('+repr(remote)+');b.mkdir();(b/"private").mkdir(mode=0o700)','CREATE')
  upload_dir=private/'SOURCE_UPLOAD';packet=old.prepare(ROOT/inputs['source_packet_path'],upload_dir)
  for part in packet['parts']:upload(upload_dir/part['name'],part['name'])
  upload(upload_dir/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
  upload(ROOT/'research/pusht_dataset192_export_fix_20261023/bootstrap_packet.py','bootstrap_packet.py')
  upload(ROOT/'research/pusht_dataset192_cloud_20261022/common.py','restore_support.py')
  call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b))\nfrom bootstrap_packet import materialize\nfrom restore_support import unpack\nv=materialize(b)\nassert v["sha256"]=='+repr(inputs['source_packet_sha256'])+'\nunpack(b/"SOURCE_PACKET.tar",b/"source",32*1024**2)','RESTORE_SOURCE')
  upload(Path(b['access_path']),'private/access.json')
  cfg=dict(context,provider_started_epoch=began,provider_lease_deadline_epoch=deadline,
   deadline_source='ROOT_FROZEN_OUTER_TASK_BOUND_CLIPPED_BY_OBSERVED_PROVIDER_IF_AVAILABLE',
   observed_provider_lease_deadline_epoch=b.get('provider_lease_deadline_epoch'),
   packet_provider=inputs['packet_provider'],packet_index_sha256=inputs['packet_index_sha256'],
   provider_binding=inputs['provider_binding'],runtime_limits=inputs['runtime_limits'])
  write(private/'JOB_CONFIG.json',cfg);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
  exchange=old.Exchange(dict(b,provider_lease_deadline_epoch=deadline),inputs,run,private,remote,session,client,adapters)
  write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,epoch=time.time(),deadline_epoch=deadline))
  code='import os,subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');f=(b/"launcher.log").open("xb");p=subprocess.Popen([sys.executable,"-B","-m","research.b1_remaining_kaggle_20261025.paired_evaluation001.job_prepare003.host003.launcher","--base",str(b),"--config-sha",'+repr(sha(private/'JOB_CONFIG.json'))+'],cwd=b/"source",env=dict(os.environ,PYTHONPATH=str(b/"source")),stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
  try:call(code,'DISPATCH_ONCE')
  except Exception as exc:write(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
  number=0;bridge_failed=False
  while True:
   old.validate_route(b);number+=1;seen={}
   for name in ('FINAL.json','JOB_STARTED.json','JOB_EXIT.json','QUEUE_STATE.json'):
    try:
     target=private/('OBS_'+str(number)+'_'+name);client.download(remote+'/'+name,str(target));seen[name]=read(target)
    except Exception:pass
   if 'QUEUE_STATE.json' in seen and not bridge_failed:
    try:exchange.tick(seen['QUEUE_STATE.json'])
    except Exception as exc:bridge_failed=True;write(run/'CREDENTIAL_BRIDGE_FAILURE.json',dict(error_type=type(exc).__name__))
   write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,epoch=time.time(),worker_failure_inferred=False))
   if all(k in seen for k in ('FINAL.json','JOB_STARTED.json','JOB_EXIT.json')):break
   if (bridge_failed or (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists() or time.time()>=deadline-900) and not (run/'STOP_UPLOADED.json').exists():
    (private/'STOP').touch();client.upload(str(private/'STOP'),remote+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
   if time.time()>deadline+300:raise TimeoutError('Original cloud terminal unresolved; no redispatch or release')
   if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual credential safety boundary; retain original endpoint')
   adapters.wait(2 if exchange.pending else 15)
  final,started,ended=seen['FINAL.json'],seen['JOB_STARTED.json'],seen['JOB_EXIT.json'];write(run/'REMOTE_FINAL.json',final)
  ref=accept(final,started,ended,context);target=private/'WHOLE_JOB_RESULT.tar'
  with target.open('xb') as stream:count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],stream)
  if count!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Independent whole-job full readback differs')
  audit=validate_archive(target,inputs['packet_index_sha256'],final)
  client.ensure();runtime.stop();runtime=adapters.runtime(latest['session'])
  call('import sys\nfrom pathlib import Path\nassert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(started['boot_id'])+'\nsys.path.insert(0,'+repr(remote+'/source')+')\nfrom research.b1_formal30_20261024.job_launcher import group_members\nassert not group_members('+str(started['process_group'])+')','FINAL_GROUP_CHECK')
  write(run/'EVALUATION_ACCEPTANCE.json',dict(context,status='WHOLE_JOB_PROVIDER_AND_CLOSED_TREE_VERIFIED',provider=ref,audit=audit,final=final))
 finally:runtime.stop()

def run(binding,ticket,closeout_only=False):
 if sys.platform!='win32':raise ValueError('Original Windows host required')
 b,inputs,_=validate(binding,ticket,require_access=not closeout_only);folder=Path(b['run_dir']);private=Path(b['private_dir'])
 private.mkdir(parents=True,exist_ok=True);old.protect(private)
 guard=read(folder/'guard/OWNER.json') if closeout_only else old.guard_identity(folder)
 if closeout_only and old.process_observation(guard)['status']!='MATCH':raise ValueError('Original retained guard required')
 adapters=old.DirectLive(b);adapters.setup(private,closeout_only=closeout_only)
 provider=old.OfficialProvider(adapters.client,adapters.store);capture=old.make_capture(private/'SDK_RESPONSES')
 error=None;release=dict(status='RETAINED_UNTIL_DURABLE_CLOSED_EVIDENCE')
 try:
  if not closeout_only:execute(b,inputs,guard,folder,private,provider,capture,adapters,binding,ticket)
  if (folder/'EVALUATION_ACCEPTANCE.json').exists():release=old.closeout(b,folder,provider,capture,adapters)
  elif not (folder/'INTENT.json').exists():release=dict(status='NO_ASSIGNMENT_REQUEST')
 except BaseException as exc:error=old.protected_error(private,'CONTROLLER_ERROR',exc)
 write(folder/('GUARD_CLOSEOUT_RESULT.json' if closeout_only else 'CONTROLLER_FINAL.json'),dict(error=error,release=release,actual_optimizer_updates=0))
 if release['status']=='RELEASE_CONFIRMED' and error is None and not (folder/'FINAL_ACCEPTANCE.json').exists():write(folder/'FINAL_ACCEPTANCE.json',dict(read(folder/'EVALUATION_ACCEPTANCE.json'),release=release))
 return 0 if error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);p.add_argument('--closeout',action='store_true');a=p.parse_args();raise SystemExit(run(a.binding,a.ticket,a.closeout))
