"""Assigned-Linux entry, direct existing B1 hooks; no allocator or scheduler.

Packet inputs must already be materialized by root's provider transport. Runtime
JSON contains paths/identity, never tokens. No independent diagnostic mode.
"""
import argparse, hashlib, json, os, signal, sys, time, math
from pathlib import Path

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
def verify_packet(packet,index_sha):
 packet=Path(packet).resolve()
 if sha(packet/'PACKET_INDEX.json')!=index_sha:raise ValueError('Host-bound packet index differs')
 for name,row in read(packet/'PACKET_INDEX.json')['files'].items():
  p=(packet/name).resolve();p.relative_to(packet)
  if not p.is_file() or p.is_symlink() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Packet member differs: '+name)
 return packet
def validate_runtime(runtime,provider,now,boot,python):
 for key in ('provider_started_epoch','provider_lease_deadline_epoch'):
  if type(runtime[key]) not in (int,float) or not math.isfinite(runtime[key]):raise ValueError('Observed finite provider timestamps required')
 if runtime['provider_started_epoch']>now:raise ValueError('Provider start cannot be in the future')
 if runtime['boot_id']!=boot:raise ValueError('Actual boot identity differs')
 if not runtime['endpoint']:raise ValueError('Actual endpoint required')
 if Path(runtime['python']).is_symlink() or Path(runtime['python']).absolute()!=Path(python).absolute():
  raise ValueError('Run with the exact non-symlink isolated interpreter; builder resolves symlinks')
 if runtime['provider_lease_deadline_epoch']-now<32150:raise ValueError('Observed provider time cannot fit unchanged finite job')
 if runtime['provider_kind'] not in ('colab','kaggle'):raise ValueError('Explicit actual provider kind required')
 config=read(Path(runtime['exchange_base'])/'JOB_CONFIG.json')
 for key in ('task_id','owner_thread'):
  if config[key]!=provider[key]:raise ValueError('Actual exchange task/owner differs')
 if config['endpoint']!=runtime['endpoint'] or config.get('provider_lease_deadline_epoch')!=runtime['provider_lease_deadline_epoch']:
  raise ValueError('Actual exchange endpoint/provider lease differs')
 access=read(Path(runtime['exchange_base'])/'private/access.json')
 if set(access)!={'access_token','expires_at_epoch','scopes'} or not access['access_token'] or access['expires_at_epoch']-now<1290:
  raise ValueError('Actual original short-lived access projection missing/insufficient')
 # Original T1 is LIVE_COLAB and uses host-mediated renewal. A Kaggle dataset or
 # notebook secret is not evidence that this renewal protocol is connected.
 if runtime['provider_kind']=='kaggle' and access['expires_at_epoch']-now<32150+900:
  raise ValueError('Kaggle long-job access unsupported: original T1 host bridge has not been deployed for this provider')
 for key in ('max_small_archive_bytes','max_result_archive_bytes','min_free_bytes'):
  if type(runtime[key]) is not int or runtime[key]<=0:raise ValueError('Explicit storage bound required')
 return config
def verify_environment(outer,template):
 import importlib.metadata as meta,ctypes.util
 if sys.version_info[:2]!=(3,13):raise ValueError('Original Linux CPython3.13 required')
 expected=dict(outer['runtime']['versions'],**template['required_native_packages'])
 for name,version in expected.items():
  if meta.version(name)!=version:raise ValueError('Original environment version differs: '+name)
 source=Path(meta.distribution('lerobot').locate_file('lerobot')).resolve()
 for name,digest in outer['runtime']['lerobot_source_hashes'].items():
  member=(source/name).resolve();member.relative_to(source)
  if sha(member)!=digest:raise ValueError('Original LeRobot implementation differs')
 if ctypes.util.find_library('OSMesa') is None:raise ValueError('Original OSMesa backend unavailable')
def run(packet,index_sha,runtime_path,work):
 if sys.platform!='linux':raise ValueError('Assigned Linux only')
 began=time.time();packet=verify_packet(packet,index_sha);runtime=read(runtime_path);work=Path(work).absolute()
 if work.exists():raise FileExistsError('Prior attempt preserved; no replay')
 deployment=packet/'deployment';outer=read(deployment/'manifest.json')
 validate_runtime(runtime,outer['runtime']['b1_provider'],time.time(),Path('/proc/sys/kernel/random/boot_id').read_text().strip(),sys.executable)
 verify_environment(outer,read(packet/'inputs/CONTRACT.json'))
 if time.time()-began>=1800:raise TimeoutError('Setup verification budget exhausted')
 # Root supplies the observed provider start, not a synthetic fresh lease.
 if time.time()-runtime['provider_started_epoch']>=1800:raise TimeoutError('Original setup budget exhausted')
 if runtime['provider_lease_deadline_epoch']>runtime['provider_started_epoch']+33950:
  raise ValueError('Provider deadline exceeds root frozen total33950')
 sys.path.insert(0,str(deployment))
 from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.build_inputs import freeze
 from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001 import production_hooks as prod
 from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.evaluation_job import run_job
 from research.b1_formal30_20261024.runtime import create
 work.mkdir(parents=True)
 write(work/'LATE_BINDING.json',dict(packet_index_sha256=index_sha,boot_id=runtime['boot_id'],endpoint=runtime['endpoint'],
  provider_started_epoch=runtime['provider_started_epoch'],provider_deadline_epoch=runtime['provider_lease_deadline_epoch'],
  python_sha256=sha(sys.executable),runtime_sha256=sha(runtime_path),entry_sha256=sha(__file__),status='ACTUAL_LOCAL_BINDING_NOT_PROVIDER_RECEIPT'))
 spec=read(packet/'SPEC_PROSPECTIVE.json');spec['project_root']=str(packet)
 spec['staging_runtime']={k:runtime[k] for k in ('python','max_small_archive_bytes','max_result_archive_bytes','min_free_bytes','termination_grace_seconds')}
 spec['staging_runtime']['exchange_config']=str(Path(runtime['exchange_base'])/'JOB_CONFIG.json')
 write(work/'SPEC.json',spec)
 freeze(work/'SPEC.json',work/'frozen')
 # Freeze is CPU validation and charged to setup, never a fabricated VM ticket.
 if time.time()-runtime['provider_started_epoch']>=1800 or runtime['provider_lease_deadline_epoch']-time.time()<32150:
  raise TimeoutError('Actual setup/provider budget no longer fits frozen job; no model opened')
 job=read(work/'frozen/JOB.json');reg=read(work/'frozen/REGISTRATION.json');staging=read(work/'frozen/STAGING.json')
 # New immutable derived job binds this concrete outer entry, not just the
 # underlying hooks. Preserve the builder's original output unchanged.
 job['preparation_entry']=dict(packet_index_sha256=index_sha,entry_sha256=sha(__file__),
  parent_job_sha256=sha(work/'frozen/JOB.json'),phase='development',confirmation_opened=False,
  provider_operation_seconds=300,per_native_complete_seconds=850)
 job.pop('job_id');job['job_id']=prod.digest(job)
 write(work/'JOB_BOUND.json',job)
 if job['production_sources']!=prod.source_bindings():raise ValueError('Execution source mismatch')
 if job['phase']!='development' or job['matrix_blueprint']['budget']['max_new_cases']!=119:raise ValueError('Exact development119 required')
 directory=work/'run';directory.mkdir()
 (directory/'STAGING.json').write_bytes((work/'frozen/STAGING.json').read_bytes())
 (directory/'LATE_BINDING.json').write_bytes((work/'LATE_BINDING.json').read_bytes())
 os.environ['B1_EXCHANGE_BASE']=runtime['exchange_base']
 def stop(signum,frame):(directory/'STOP').touch(exist_ok=True)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 start=time.time()
 _,boundary=create(deployment,outer)
 class Hooks(prod.ProductionHooks):
  """Bound real publications and avoid reserving a case without full closeout room."""
  def publish(self,*args,**kwargs):
   from io_common import bounded
   with bounded(min(300,max(.001,self.deadline-time.time()))):return super().publish(*args,**kwargs)
  def reserve_job(self,*args):
   from io_common import bounded
   with bounded(min(900,max(.001,self.deadline-time.time()-900))):return super().reserve_job(*args)
  def prepare(self,key,case):
   if case['phase']!='development':raise ValueError('Confirmation closed for this job')
   if self.deadline-time.time()-900<850:
    write(directory/'NATIVE_BUDGET_BOUNDARY.json',dict(next_case=key,status='NOT_RUN',reason='Need250compute+300reserve+300result before900closeout'))
    raise TimeoutError('Unopened native case cannot fit complete850s operation')
   return super().prepare(key,case)
  def reserve(self,started,base):
   if self.deadline-time.time()-900<850:raise TimeoutError('Preparation consumed native complete-operation reserve; no dispatch')
   return super().reserve(started,base)
  def run(self,command,base,bound):
   if self.deadline-time.time()-900<bound+300:raise TimeoutError('No result-publication reserve; no child dispatch')
   return super().run(command,base,bound)
  def persist_job(self,directory,finished):
   cells={}
   for key,case in self.job['matrix_blueprint']['cases'].items():
    folder=Path(directory)/'matrix'/key
    if case['disposition']=='RETAINED_NO_REPLAY':state='RETAINED_HISTORICAL_POLICY_FAILURE_NO_REPLAY'
    elif case['phase']=='confirmation':state='CONFIRMATION_CLOSED_NOT_RUN'
    elif (folder/'FINISHED.json').exists():state=read(folder/'FINISHED.json')['status']
    elif (folder/'STARTED.json').exists():state='RESERVED_UNRESOLVED_NO_REPLAY'
    else:state='NOT_RUN'
    cells[key]=dict(state=state,started=(folder/'STARTED.json').exists(),durable=(folder/'DURABLE.json').exists())
   write(Path(directory)/'ALL360_OUTCOMES.json',dict(cells=cells,confirmation_opened=False))
   return super().persist_job(directory,finished)
 hooks=Hooks(job,reg,staging,directory,boundary,started_epoch=start)
 # 5*300 diagnostic compute + 5*300 publications + scope/reservation/search
 # 3*300 + first native850 + closeout900. No diagnostics-only budget plan.
 if hooks.deadline-time.time()<5650:raise TimeoutError('Cannot fit five diagnostics and first full native operation')
 result=run_job(job,reg,directory,hooks,started_epoch=start)
 # Outer existing run_job also saves/publishes partials in finally. No retry.
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for key in ('packet','index-sha256','runtime','work'):p.add_argument('--'+key,required=True)
 a=p.parse_args();result=run(a.packet,a.index_sha256,a.runtime,a.work);print(result['status'])
 raise SystemExit(0 if result['error'] is None else 2)
