"""Cloud-only CPU setup. This module does nothing on import."""
import hashlib,importlib.util,json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path,PurePosixPath
EXACT='3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def safe(name):
 p=PurePosixPath(name)
 if p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('UNSAFE_PATH')
 return p
def check(p,r):
 if Path(p).is_symlink() or Path(p).stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:raise ValueError('INPUT_BYTES')
def unpack(path,dest):
 dest.mkdir(exist_ok=False)
 with tarfile.open(path) as tar:
  seen=set()
  for m in tar:
   safe(m.name)
   if m.name in seen:raise ValueError('DUPLICATE')
   if m.isdir():
    (dest/m.name).mkdir(parents=True,exist_ok=True);seen.add(m.name);continue
   if not m.isfile():raise ValueError('NONREGULAR')
   seen.add(m.name);p=dest/m.name;p.parent.mkdir(parents=True,exist_ok=True)
   with p.open('xb') as f:f.write(tar.extractfile(m).read())
def mount(ref):return Path('/kaggle/input/datasets')/ref

def run(source,binding,started):
 if sys.platform!='linux' or not Path('/kaggle/input').exists():raise RuntimeError('KAGGLE_LINUX_ONLY')
 source=Path(source);home=Path('/kaggle/temp/contact052');home.mkdir(exist_ok=False)
 out=Path('/kaggle/working/contact052');out.mkdir(exist_ok=False)
 env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PIP_NO_INDEX='1',MUJOCO_GL='disable')
 def command(argv,env_override=None,deadline=None):
  remaining=(deadline or started+900)-time.monotonic()
  if remaining<=0:raise TimeoutError('SETUP_DEADLINE')
  subprocess.run(list(map(str,argv)),cwd=source,env=env_override or env,timeout=remaining,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 catalog=read(source/'CATALOG052.json')
 signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('ABSOLUTE_STAGE_DEADLINE')))
 signal.setitimer(signal.ITIMER_REAL,max(.001,started+900-time.monotonic()))
 try:
  # Link mounted immutable assets rather than copy them into the source bundle.
  target=source/'.runtime/act_eval_suffix_20261024/inputs001/native';target.parent.mkdir(parents=True,exist_ok=True)
  native_mount=mount('lotus30/doastra-act-time-formal36-bound-20261025-v7')/'native'
  for name,row in catalog['package'].items():
   if name.startswith('native/') or name=='cold_inputs/environment_metadata.json':check(mount(row['ref'])/safe(row['source']),row)
  target.symlink_to(native_mount,target_is_directory=True)
  runtime=home/'runtime';runtime.mkdir()
  for name,row in catalog['runtime'].items():
   p=mount('lotus30/act-exact-runtime-cpu001-input')/safe(name);check(p,row)
   if name.endswith('.deb'):command(['dpkg-deb','--extract',p,runtime])
  env['LD_LIBRARY_PATH']=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
  exact=runtime/'usr/bin/python3.13';base=dict(env,PYTHONHOME=str(runtime/'usr'))
  command([exact,'-B','-c','import sys;assert sys.version=='+repr(EXACT)],base)
  command([exact,'-m','venv','--without-pip',home/'venv'],base);python=home/'venv/bin/python'
  training=mount('lotus30/doastra-original-cp313-environment-20261024-v2')
  if sha(training/'manifest.json')!=catalog['training_manifest_sha256']:raise ValueError('TRAINING_MANIFEST')
  np_rows=[r for r in catalog['training_manifest']['assets'] if r['relative_path'].startswith('wheels/numpy-')]
  if len(np_rows)!=1:raise ValueError('NUMPY_WHEEL_AMBIGUOUS')
  r=np_rows[0];wheel=training/safe(r['relative_path']);check(wheel,dict(bytes=r['size_bytes'],sha256=r['sha256']))
  command([sys.executable,'-m','pip','--python',python,'install','--no-index','--no-deps',wheel])
  access=binding['access'];path=mount(access['ref'].rsplit('/',1)[0])/'access.json';check(path,access)
  grant=read(path)
  if set(grant)!={'access_token','expires_at_epoch','scopes'} or grant['expires_at_epoch']<=time.time()+900:raise ValueError('FRESH_SHORT_GRANT_REQUIRED')
  spec=importlib.util.spec_from_file_location('original_drive_transport',source/'drive_transport.py');transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
  api=transport.DriveAPI(transport.ShortAuth(path));r=catalog['native'];archive=home/'native.tar'
  with archive.open('xb') as f:api.verify_bytes(r['file_id'],r['sha256'],r['bytes'],f)
  check(archive,r);native=home/'native_wheels';unpack(archive,native)
  if sha(native/'manifest.json')!=r['manifest_sha256']:raise ValueError('NATIVE_MANIFEST')
  for a in read(native/'manifest.json')['assets']:check(native/safe(a['path']),a)
  # Native-only lock; no policy/Torch training environment installation.
  command([sys.executable,'-m','pip','--python',python,'install','--no-index','--no-deps','--require-hashes','--find-links',native,'-r',native/'requirements.lock'])
  metadata=read(mount('lotus30/doastra-act-time-formal36-bound-20261025-v7')/'cold_inputs/environment_metadata.json')
  verify='import mujoco,numpy,hashlib;from pathlib import Path;assert mujoco.__version__=="3.3.7";assert hashlib.sha256((Path(mujoco.__file__).parent/"libmujoco.so.3.3.7").read_bytes()).hexdigest()=='+repr(metadata['mujoco_library_sha256'])
  command([python,'-B','-c',verify])
  if time.monotonic()>started+900:raise TimeoutError('SETUP_EXHAUSTED')
  dest=source/'reports/project_status_20261028/act_contact052/cloud052'
  signal.setitimer(signal.ITIMER_REAL,min(180,max(.001,started+1080-time.monotonic())))
  command([python,'-B','-m','research.act_continuation_20261027.contact052.launch','--destination',dest],deadline=min(started+1080,time.monotonic()+180))
 except Exception as e:
  with (out/'DEPLOY_RESULT.json').open('x') as f:json.dump(dict(status='SETUP_OR_REPLAY_NOT_ACCEPTED',error_type=type(e).__name__,native_result_must_be_checked=True),f)
 finally:
  signal.setitimer(signal.ITIMER_REAL,max(.001,started+1200-time.monotonic()))
  dest=source/'reports/project_status_20261028/act_contact052/cloud052'
  if dest.exists():
   size=0
   for name in ('RESULT.json','SUPERVISOR.json','CONTACTS.jsonl'):
    p=dest/name
    if p.exists():
     size+=p.stat().st_size
     if size>10485760:raise ValueError('WORKER_OUTPUT_CAP')
     (out/name).write_bytes(p.read_bytes())
  if not (out/'DEPLOY_RESULT.json').exists():
   with (out/'DEPLOY_RESULT.json').open('x') as f:json.dump(dict(status='WORKER_RETURNED_NOT_SCIENTIFIC_ACCEPTANCE',wall_seconds=time.monotonic()-started),f)
  signal.setitimer(signal.ITIMER_REAL,0)
