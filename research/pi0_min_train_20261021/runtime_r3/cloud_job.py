"""pi0-specific bootstrap/child for the frozen R3 scientific capsule."""
import hashlib,importlib.util,json,os,shutil,subprocess,sys,tarfile,time,traceback,urllib.request
from pathlib import Path

def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
def extract(p,d):
 d.mkdir(exist_ok=False)
 with tarfile.open(p) as tf:
  for m in tf.getmembers():
   rel=Path(m.name)
   if not m.isfile() or rel.is_absolute() or '..' in rel.parts or ':' in m.name:raise ValueError('Unsafe package member')
   out=d/rel;out.parent.mkdir(parents=True,exist_ok=True)
   with tf.extractfile(m) as a,out.open('xb') as b:shutil.copyfileobj(a,b)

def configuration(config):
 cfg=read(config);case=read(cfg['case_path'])
 if sha(cfg['case_path'])!=cfg['case_sha256'] or sha(cfg['contract_path'])!=case['contract_sha256']:raise ValueError('Case/contract identity')
 if cfg['owner_thread']!=case['owner_thread']:raise ValueError('Scientific owner identity')
 if case['namespace_request']!='pi0' or case['requested_hardware']!='A100':raise ValueError('pi0 A100 only')
 if sha(cfg['transport_path'])!=cfg['transport_sha256']:raise ValueError('Transport identity')
 if read(cfg['namespace'])['line']!='pi0':raise ValueError('pi0 namespace required')
 for name,expected in [('package',case['package']),('environment',case['environment']),*case['environment_support'].items()]:
  ref=cfg['references'][name]
  if not ref.get('file_id') or any(ref[k]!=expected[k] for k in ('bytes','sha256')):raise ValueError('Provider reference identity: '+name)
 return cfg,case

def run(config):
 cfg,case=configuration(config);root=Path(cfg['work']);package=root/'package';runroot=root/'run'
 root.mkdir(exist_ok=False);runroot.mkdir()
 spec=importlib.util.spec_from_file_location('pi0_remote_transport',cfg['transport_path']);tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
 api=tr.DriveAPI(tr.ShortAuth(cfg['access_path']));store=tr.Store(api,private=root/'.private/store');store.bind_namespace(read(cfg['namespace']),'pi0')
 def state(phase,**kw):tr.save(root/'STATE.json',dict(phase=phase,epoch=time.time(),**kw))
 def get(ref,out):
  with out.open('xb') as f:api.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],output=f)
  if out.stat().st_size!=ref['bytes'] or sha(out)!=ref['sha256']:raise ValueError('Actual restored asset identity')
 def put(p,label):return store.put(p,'pi0',case['task_id']+'-'+case['case_id'][:12]+'-'+label,sha(p),p.stat().st_size)
 def command(argv,label,cwd=root,env=None):
  state(label)
  with (runroot/(label+'.log')).open('xb') as log:
   p=subprocess.run(list(map(str,argv)),cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
  write(runroot/(label+'_EXIT.json'),dict(exit_code=p.returncode,stdout_closed=True))
  if p.returncode:raise RuntimeError('Child failed: '+label)
 result=dict(status='PI0_NOT_STARTED',actual_optimizer_updates=0);science_entered=False;passed=False
 try:
  state('STORAGE_PROBE');probe=runroot/'PROBE.json';write(probe,dict(endpoint=cfg['endpoint'],case_id=case['case_id']))
  write(runroot/'PROBE_PROVIDER.json',put(probe,'PROBE'))
  import psutil
  if sys.version_info[:2]!=(3,13):raise RuntimeError('Fixed environment requires CPython3.13')
  if psutil.virtual_memory().available<case['capacity']['min_host_available_bytes']:raise RuntimeError('Actual host memory insufficient')
  if shutil.disk_usage(root).free<case['capacity']['min_free_bytes']:raise RuntimeError('Actual VM disk insufficient')
  state('RESTORE_PACKAGE');get(cfg['references']['package'],root/'source.tar');extract(root/'source.tar',package)
  for name,digest in case['package']['members_sha256'].items():
   if sha(package/name)!=digest:raise ValueError('Package member drift: '+name)
  if sha(package/'CONTRACT.json')!=case['contract_sha256']:raise ValueError('Scientific contract drift')
  (package/'.private').mkdir(mode=0o700);shutil.copyfile(cfg['access_path'],package/'.private/access.json');os.chmod(package/'.private/access.json',0o600)
  state('RESTORE_EXISTING_ENVIRONMENT');get(cfg['references']['environment'],root/'environment.tar');extract(root/'environment.tar',root/'frozen')
  command([sys.executable,'-m','venv','--without-pip',root/'venv'],'CREATE_VENV')
  py=root/'venv/bin/python'
  command([sys.executable,'-m','pip','--python',py,'install','--no-index','--require-hashes','--find-links',root/'frozen/wheels','-r',root/'frozen/linux_requirements.lock'],'RESTORE_LOCK')
  get(cfg['references']['supplements'],root/'supplements.tar');extract(root/'supplements.tar',root/'supplements')
  wheels=sorted((root/'supplements').rglob('*.whl'))
  if wheels:command([sys.executable,'-m','pip','--python',py,'install','--no-index','--no-deps',*wheels],'RESTORE_SUPPLEMENTS')
  env=dict(os.environ,PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
  values=dict(python=str(py),host_python=sys.executable,package_root=str(package),run_root=str(runroot))
  expand=lambda argv:[v.format(**values) for v in argv]
  command(expand(case['environment_overlay']['argv']),'PI0_OVERLAY',cwd=package,env=env)
  # Preserve the actual overlay binaries/lock immediately; shared wheelhouse is referenced.
  overlay=root/'PI0_ENVIRONMENT_OVERLAY.tar'
  with tarfile.open(overlay,'x') as tf:
   for p in sorted((runroot/'overlay').rglob('*')):
    if p.is_file() and (p.suffix=='.whl' or p.name in ('ENVIRONMENT_VERIFIED.json','install.log','pip_check.log')):
     tf.add(p,arcname=p.relative_to(runroot/'overlay').as_posix(),recursive=False)
   tf.add(package/'ENVIRONMENT_OVERLAY_R2.json',arcname='OVERLAY_LOCK.json',recursive=False)
  write(runroot/'ENVIRONMENT_PROVIDER.json',put(overlay,'ENVIRONMENT'))
  device_code="import torch,json,sys; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); p=torch.cuda.get_device_properties(0); assert 'A100' in p.name; json.dump(dict(name=p.name,total_memory=p.total_memory,torch=torch.__version__,bf16=True),open(sys.argv[1],'x'))"
  command([py,'-B','-c',device_code,runroot/'DEVICE.json'],'DEVICE_CHECK',env=env)
  state('FETCH_PINNED_BASE');base=case['public_base'];target=package/base['target'];pending=target.with_suffix('.pending')
  with urllib.request.urlopen(base['url'],timeout=90) as response,pending.open('xb') as f:
   received=0
   while True:
    block=response.read(8*1024**2)
    if not block:break
    f.write(block);received+=len(block)
    if received%(128*1024**2)==0:state('FETCH_PINNED_BASE',received_bytes=received,total_bytes=base['bytes'])
   f.flush();os.fsync(f.fileno())
  if pending.stat().st_size!=base['bytes'] or sha(pending)!=base['sha256']:raise ValueError('Full public pretrained Base SHA differs')
  os.link(pending,target);pending.unlink();write(runroot/'BASE_VERIFIED.json',dict(bytes=base['bytes'],sha256=base['sha256'],revision=base['revision']))
  command(expand(case['preflight_argv']),'REAL_PI0_PREFLIGHT',cwd=package,env=env)
  science_entered=True
  command(expand(case['argv'][0]),'PI0_REAL_3_PLUS_1',cwd=package,env=env)
  command(expand(case['acceptance_argv'])+['--output',str(runroot/'SCIENCE_ACCEPTANCE.json')],'PI0_ACCEPTANCE',cwd=package,env=env)
  result=read(runroot/'SCIENCE_ACCEPTANCE.json');passed=True
 except BaseException as error:
  result=dict(status='PI0_EXECUTION_FAILED',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),
   actual_optimizer_updates='UNKNOWN_SEE_JOURNAL' if science_entered else 0,science_child_entered=science_entered)
 finally:
  write(runroot/'LOCAL_RESULT.json',result);state('FINAL_PERSISTENCE',child_pass=passed)
  if (package/'research/pi0_min_train_20261021/evidence.py').is_file():
   sys.path.insert(0,str(package))
   from research.pi0_min_train_20261021.evidence import export
   try:export(package,runroot/'science_evidence.tar')
   except BaseException as error:write(runroot/'EVIDENCE_EXPORT_ERROR.json',dict(error_type=type(error).__name__))
  final=root/'final.tar'
  with tarfile.open(final,'x') as tf:
   for p in sorted(runroot.iterdir()):
    if p.is_file() and (p.suffix in ('.json','.log') or p.name=='science_evidence.tar'):tf.add(p,arcname=p.name,recursive=False)
  try:
   receipt=put(final,'FINAL');write(root/'FINAL_PROVIDER_RECEIPT.json',receipt)
   write(root/'FINAL.json',dict(status='PI0_FINAL_REQUIRES_RELEASE',child_pass=passed,terminal_provider_commit=True,
    provider=receipt,actual_counters=result.get('actual_call_counts',{}),actual_optimizer_updates=result.get('actual_optimizer_updates','UNKNOWN'),science_result=result))
  except BaseException as error:write(root/'PERSISTENCE_ERROR.json',dict(error_type=type(error).__name__))
  write(root/'LOCAL_RESULT.json',result);state('FINISHED',child_pass=passed)

if __name__=='__main__':
 if sys.argv[1]=='--check-config':
  cfg,case=configuration(sys.argv[2]);print(json.dumps(dict(status='EXACT_PI0_CONFIGURATION_PASS_BEFORE_PROVIDER',case_id=case['case_id'],network_calls=0)))
 else:run(sys.argv[1])
