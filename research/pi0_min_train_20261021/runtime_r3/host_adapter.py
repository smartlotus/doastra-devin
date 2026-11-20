"""pi0-only Plan for E's frozen Windows host runner and kernelV3."""
import io,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(SHARED));sys.path.insert(0,str(ROOT))
from binding import POLICY,read,sha,write
from consumer import guard_identity
from send_diagnostics_v3 import protected_error
from contents_readback_v4 import ReadbackLiveV4
from host_runner import acquire
from finite_adapter import valid_closed,provider_final

OWNER='01a15efa-5115-7262-9b5e-9f2796bd831e'
SCOPE='PI0-WIN-R3-A100-HOST'
CASE='plans/pi0_min_train_20261021/EXECUTION_CASE_R3.json'
CASE_SHA='9af957f4f892999101e2c38104e1debe2e1fa28e99940c961ed18c9312027a92'
CLOUD='research/pi0_min_train_20261021/runtime_r3/cloud_job.py'

def validate(path,ticket_path=None,root=ROOT,require_access=True):
 root=Path(root).resolve();b=read(path);case=read(root/CASE)
 if (b.get('schema')!='pi0.windows.host_binding.v3' or b.get('owner_thread')!=OWNER or b.get('scope')!=SCOPE
     or b.get('case_sha256')!=CASE_SHA or sha(root/CASE)!=CASE_SHA or b.get('case_path')!=CASE
     or b.get('scientific_task_id')!=case['task_id'] or b.get('case_kind')!='pi0'
     or b.get('policy_mode')!=POLICY or b.get('user_time_cap')!='NO_USER_CAP' or b.get('user_CU_cap')!='NO_USER_CAP'
     or b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2' or b.get('entry_revision')!='SHARED_INIT_QUERY_R6_PARITY_V3'
     or b.get('sdk_request')!={'variant':'GPU','accelerator':'A100','shape':0}):raise ValueError('Exact pi0 R3/A100 policy identity required')
 if sha(root/case['contract_path'])!=case['contract_sha256']:raise ValueError('Frozen science contract drift')
 for name,frozen in [('package',case['package']),('environment',case['environment']),*case['environment_support'].items()]:
  ref=b['references'][name]
  if not ref.get('file_id') or any(ref[k]!=frozen[k] for k in ('bytes','sha256')):raise ValueError('Provider reference differs: '+name)
 for name,digest in b['source_sha256'].items():
  p=(root/name).resolve();p.relative_to(root)
  if sha(p)!=digest:raise ValueError('Frozen host dependency differs: '+name)
 for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root)
 if b.get('qualification_only') is False and (Path(b['canonical_project_root']).resolve()!=root or not(root/'.git').exists()):raise ValueError('Canonical project required')
 if read(root/b['namespace_path'])['line']!='pi0':raise ValueError('Wrong namespace')
 if require_access:
  token=read(b['access_path'])
  if (sha(b['access_path'])!=b.get('initial_access_sha256') or token['expires_at_epoch']!=b.get('initial_access_expiry_epoch')
      or set(token)!={'access_token','expires_at_epoch','scopes'} or not token['access_token'] or token['expires_at_epoch']<=time.time()+b['initial_access_minimum_valid_seconds']):
   raise ValueError('Actual S access cannot cover registered initial safety window')
 if ticket_path:
  expected=dict(status='PI0_WINDOWS_MIN_TRAIN_ADMITTED',scope=SCOPE,owner_thread=OWNER,host_binding_sha256=sha(path),
   case_sha256=CASE_SHA,contract_sha256=case['contract_sha256'],resource_policy_mode=POLICY,
   user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',hardware='GPU',accelerator='A100')
  if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact pi0 public ticket required')
 return b,case,read(root/case['contract_path'])

def execute(b,case,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
 owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
 session=adapters.store.get(b['alias']);notebook=owned['notebook_uuid'];base=b['remote_prefix']+'_'+notebook.replace('-','')
 if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Own exact session differs')
 client=adapters.contents(session);runtime=adapters.runtime(session)
 write(run/'REMOTE_BINDING.json',dict(base=base,endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id']))
 def call(code,label):
  outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
  if any(v.get('output_type')=='error' for v in outputs):raise RuntimeError(label+' remote error; private evidence retained')
 try:
  write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],base=base,epoch=time.time()))
  call('from pathlib import Path\nimport os\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n','REMOTE_CREATE')
  uploads={'cloud_case.py':ROOT/CLOUD,'finite_launcher.py':SHARED/'finite_launcher.py',
   'CASE.json':ROOT/CASE,'CONTRACT.json':ROOT/case['contract_path'],'NAMESPACE.json':ROOT/b['namespace_path'],
   'drive_transport.py':ROOT/b['remote_transport_path']}
  for name,source in uploads.items():
   client.upload(str(source),base+'/'+name);target=private/('READBACK_'+name);client.download(base+'/'+name,str(target))
   if sha(target)!=sha(source):raise ValueError('Exact bootstrap transfer differs: '+name)
  # Follow the actually verified direct upload/readback/private promotion sequence.
  digest=sha(b['access_path']);candidate=base+'/private/access_candidate_'+digest+'.json'
  client.upload(b['access_path'],candidate);target=private/'ACCESS_READBACK.json';client.download(candidate,str(target))
  if sha(target)!=digest:raise ValueError('Access candidate full readback differs')
  promote='from pathlib import Path\nimport os,hashlib\ns=Path('+repr(candidate)+');d=Path('+repr(base+'/private/access.json')+');assert not d.exists();assert hashlib.sha256(s.read_bytes()).hexdigest()=='+repr(digest)+';os.replace(s,d);os.chmod(d,0o600)\n'
  try:call(promote,'PRIVATE_PROMOTION')
  except Exception:
   # Reconcile only the destination bytes; never rerun promotion or create another VM.
   proof=private/'PROMOTION_GET_READBACK.json';client.download(base+'/private/access.json',str(proof))
   if sha(proof)!=digest:raise ValueError('Private promotion outcome unresolved')
  cfg=dict(work=base+'/work',case_path=base+'/CASE.json',case_sha256=CASE_SHA,contract_path=base+'/CONTRACT.json',
   contract_sha256=case['contract_sha256'],owner_thread=OWNER,namespace=base+'/NAMESPACE.json',
   transport_path=base+'/drive_transport.py',transport_sha256=sha(ROOT/b['remote_transport_path']),
   access_path=base+'/private/access.json',references=b['references'],endpoint=owned['endpoint'],notebook_uuid=notebook)
  write(private/'CLOUD_CONFIG.json',cfg);client.upload(str(private/'CLOUD_CONFIG.json'),base+'/CLOUD_CONFIG.json')
  client.download(base+'/CLOUD_CONFIG.json',str(private/'CLOUD_CONFIG_READBACK.json'))
  if sha(private/'CLOUD_CONFIG.json')!=sha(private/'CLOUD_CONFIG_READBACK.json'):raise ValueError('Actual cloud configuration roundtrip differs')
  code='import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"finite_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)\n'
  write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id'],epoch=time.time()))
  try:call(code,'COMPUTE_DISPATCH')
  except Exception as error:write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False,epoch=time.time()))
  number=0
  while True:
   if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():raise RuntimeError('Own STOP requested')
   if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual access expiry save boundary; preserve partial outcome')
   number+=1;seen={};errors=[]
   for name in ('HOST_FINAL.json','HOST_JOB_EXIT.json','HOST_OWNER.json','work/STATE.json'):
    try:
     target=private/('OBS_'+str(number)+'_'+name.replace('/','_'));client.download(base+'/'+name,str(target));seen[name]=read(target)
    except Exception as error:errors.append(dict(name=name,type=type(error).__name__))
   final=seen.get('HOST_FINAL.json');ended=seen.get('HOST_JOB_EXIT.json')
   if not final or not ended:
    try:
     delivered=provider_final(adapters.drive,b,case,owned)
     if delivered:final=delivered;ended=delivered['child_exit']
    except Exception as error:errors.append(dict(name='PROVIDER_FINAL',type=type(error).__name__))
   if final and ended:valid_closed(final,ended,b,case,owned)
   write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=errors,epoch=time.time(),observation_failure_is_worker_failure=False))
   if final and ended:break
   adapters.wait(min(60,15+5*number))
  write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
  cloud=final['cloud_result'];actual=cloud.get('actual_counters',{})
  if ended['exit_code']!=0 or cloud.get('child_pass') is not True or cloud.get('terminal_provider_commit') is not True:
   raise RuntimeError('pi0 scientific child or terminal persistence failed')
  if any(actual.get(k)!=n for k,n in case['acceptance']['actual_call_counts'].items()):raise ValueError('pi0 physical work counts differ')
  ref=cloud['provider'];size=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
  if size!=ref['bytes']:raise ValueError('Independent terminal provider readback differs')
  write(run/'PI0_ACCEPTANCE.json',dict(status='PI0_REAL_LOOP_PASS_RELEASE_PENDING',actual_optimizer_updates=4,
   actual_model_loads=2,actual_counters=actual,formal_optimizer_updates=0,native_rollouts=0,
   provider_full_SHA256=True,artifact=ref,endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id']))
 finally:runtime.stop()

class Plan:
 guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error);live_factory=ReadbackLiveV4
 acceptance_file='PI0_ACCEPTANCE.json';success_status='MINIMAL_TRAINING_LOOP_PASS'
 validate=staticmethod(validate);execute=staticmethod(execute)
 @staticmethod
 def observation(inputs):return None
 @staticmethod
 def actual_updates(run):
  path=run/'REMOTE_FINAL.json'
  if not path.is_file():return 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'
  return read(path).get('cloud_result',{}).get('actual_optimizer_updates','UNKNOWN_NO_SCIENTIFIC_RECEIPT')
