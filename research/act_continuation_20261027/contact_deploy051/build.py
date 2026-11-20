"""Offline051 builder. Never imports provider clients or reads credentials."""
import argparse,hashlib,io,json,shutil,tarfile,time
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/project_status_20261028/act_contact_deploy051'
SUPPLEMENT='lotus30/act-contact-source051';KERNEL='lotus30/act-contact-cpu051'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2)
def validate_access(a):
 if set(a)!={'ref','bytes','sha256','expires_at_epoch'} or not a['ref'].startswith('lotus30/') or not a['ref'].rsplit('/',1)[1].isdigit():raise ValueError('PUBLIC_ACCESS_BINDING_ONLY')
 if type(a['bytes'])!=int or a['bytes']<=0 or len(a['sha256'])!=64 or a['expires_at_epoch']<=time.time()+1260:raise ValueError('ACCESS_LIFETIME_OR_DIGEST')
 return a
def notebook(binding):
 code='''import hashlib,json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path,PurePosixPath
started=time.monotonic()
mount=Path('/kaggle/input/datasets/lotus30/act-contact-source051')
binding=json.loads((mount/'BINDING.json').read_bytes())
assert hashlib.sha256((mount/'BINDING.json').read_bytes()).hexdigest()==BINDING_SHA
assert binding['access'] is not None, 'Root must render fresh public access binding before publication'
assert binding['access']['expires_at_epoch']>time.time()+1260
assert not os.environ.get('NVIDIA_VISIBLE_DEVICES','') or os.environ.get('NVIDIA_VISIBLE_DEVICES') in ('none','void')
original=Path('/kaggle/input/datasets/lotus30/act-feedback-source039/source026.bin')
assert hashlib.sha256(original.read_bytes()).hexdigest()==binding['original039_archive_sha256']
archive=mount/'source051.bin'
assert archive.stat().st_size==binding['archive_bytes']
assert hashlib.sha256(archive.read_bytes()).hexdigest()==binding['archive_sha256']
source=Path('/kaggle/temp/contact051_source');source.mkdir(exist_ok=False)
with tarfile.open(archive) as tar:
 seen=set()
 for m in tar:
  rel=PurePosixPath(m.name)
  assert m.isfile() and not rel.is_absolute() and '..' not in rel.parts and chr(92) not in m.name and m.name not in seen
  seen.add(m.name);raw=tar.extractfile(m).read();assert hashlib.sha256(raw).hexdigest()==binding['members'][m.name]
  p=source/m.name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
 assert seen==set(binding['members'])
config=source/'DEPLOY_BINDING.json';config.write_text(json.dumps(binding))
body='import json,sys;from pathlib import Path;from research.act_continuation_20261027.contact_deploy051.entry import run;run(sys.argv[1],json.loads(Path(sys.argv[2]).read_bytes()),float(sys.argv[3]))'
p=subprocess.Popen([sys.executable,'-B','-c',body,str(source),str(config),str(started)],cwd=source,env=dict(os.environ,PYTHONPATH=str(source),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 p.wait(timeout=max(.001,started+1200-time.monotonic()))
finally:
 try:os.killpg(p.pid,signal.SIGKILL)
 except ProcessLookupError:pass
 p.wait()
print('CPU051 entry exited; inspect contact051 receipts; no automatic scientific acceptance')
'''
 # Do not infer GPU allocation from environment strings; request schema is explicit.
 code=code.replace("assert not os.environ.get('NVIDIA_VISIBLE_DEVICES','') or os.environ.get('NVIDIA_VISIBLE_DEVICES') in ('none','void')\n",'')
 raw=json.dumps(binding,indent=2).encode();code='BINDING_SHA='+repr(sha(raw))+'\n'+code
 compile(code,'contact051','exec')
 return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
def request(nb,access):
 refs=[SUPPLEMENT+'/1','lotus30/act-feedback-source039/1','lotus30/doastra-act-time-formal36-bound-20261025-v7/1','lotus30/act-exact-runtime-cpu001-input/1','lotus30/doastra-original-cp313-environment-20261024-v2/1']
 if access:refs.append(access['ref'])
 return dict(slug=KERNEL,new_title='ACT original-action CPU contact051',text=json.dumps(nb),language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_data_sources=refs,kernel_data_sources=[],session_timeout_seconds=1200)
def build(destination,access=None):
 destination=Path(destination).resolve();destination.relative_to(OUT.resolve())
 files=[ROOT/'research/__init__.py']+list((ROOT/'research/act_continuation_20261027/contact050').glob('*.py'))+[ROOT/'research/act_continuation_20261027/contact_deploy051/entry.py',ROOT/'reports/project_status_20261028/act_contact050/PLAN002.json']
 for i in range(6):
  base=ROOT/f'reports/project_status_20261028/act_feedback_deploy039/actual047/measurement/case{i:02}'
  files.extend([base/'STEPS.jsonl',base/'OPEN.json'])
 members={p.relative_to(ROOT).as_posix():p.read_bytes() for p in files}
 members['CATALOG051.json']=(ROOT/'reports/act_time_kaggle_20261026/revision007_launch/ASSET_CATALOG_001.json').read_bytes()
 members['drive_transport.py']=(ROOT/'research/pusht_formal_act_20261024/runtime_assets/drive_transport.py').read_bytes()
 old=json.loads((ROOT/'reports/project_status_20261028/act_feedback_deploy039/build003/BINDING026.json').read_bytes())
 assert sha(members['drive_transport.py'])==old['members']['research/pusht_formal_act_20261024/runtime_assets/drive_transport.py']
 assert sha(members['CATALOG051.json'])==old['members']['reports/act_time_kaggle_20261026/revision007_launch/ASSET_CATALOG_001.json']
 total=sum(map(len,members.values()));free=shutil.disk_usage(ROOT).free
 existing=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0
 if existing+total+1024*1024>30*1024**2:raise RuntimeError('TOTAL_LOCAL_OUTPUT_CAP')
 if free-total*2<3*1024**3 or total>15*1024**2:raise RuntimeError('DISK_FLOOR_OR_SMALL_PACKAGE_CAP')
 destination.mkdir(parents=True,exist_ok=False)
 with tarfile.open(destination/'source051.bin','w') as tar:
  for name,raw in sorted(members.items()):
   info=tarfile.TarInfo(name);info.size=len(raw);info.mtime=0;info.mode=0o644;tar.addfile(info,io.BytesIO(raw))
 archive=destination/'source051.bin'
 binding=dict(schema='CONTACT051_CPU_SUPPLEMENT',archive_sha256=sha(archive.read_bytes()),archive_bytes=archive.stat().st_size,members={k:sha(v) for k,v in members.items()},access=validate_access(access) if access else None,original039_ref='lotus30/act-feedback-source039/1',original039_archive_sha256=old['archive_sha256'],plan050_sha256=sha(members['reports/project_status_20261028/act_contact050/PLAN002.json']),setup_seconds=900,worker_wall_seconds=180,worker_cpu_seconds=120,closeout_seconds=120,total_seconds=1200,worker_output_bytes=10485760,automatic_replay=False)
 write(destination/'BINDING.json',binding);nb=notebook(binding);write(destination/'notebook.ipynb',nb);write(destination/'REQUEST_FIELDS.json',request(nb,binding['access']))
 write(destination/'dataset-metadata.json',dict(id=SUPPLEMENT,title='ACT contact051 CPU supplement',licenses=[dict(name='other')],isPrivate=True))
 write(destination/'BUILD_RECEIPT.json',dict(status='PREPARED_NOT_PUBLISHED' if access else 'DRAFT_REQUIRES_FRESH_ACCESS_BINDING',disk_free_before=free,archive_bytes=archive.stat().st_size,members=len(members),provider_calls=0,native_calls=0,local_bytes=sum(p.stat().st_size for p in destination.iterdir())))
 return binding
def render(existing,destination,access):
 existing=Path(existing).resolve();existing.relative_to(OUT.resolve());destination=Path(destination).resolve();destination.relative_to(OUT.resolve())
 binding=json.loads((existing/'BINDING.json').read_bytes());archive=existing/'source051.bin'
 if sha(archive.read_bytes())!=binding['archive_sha256']:raise ValueError('SEALED_ARCHIVE_CHANGED')
 binding['access']=validate_access(access);destination.mkdir(exist_ok=False)
 write(destination/'BINDING.json',binding);nb=notebook(binding);write(destination/'notebook.ipynb',nb);write(destination/'REQUEST_FIELDS.json',request(nb,binding['access']))
 write(destination/'dataset-metadata.json',dict(id=SUPPLEMENT,title='ACT contact051 CPU supplement',licenses=[dict(name='other')],isPrivate=True))
 write(destination/'PUBLICATION_INPUTS.json',dict(source051_bin=str(archive),binding=str(destination/'BINDING.json'),dataset_metadata=str(destination/'dataset-metadata.json'),private=True,version=1,provider_calls=0))
 return binding
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,default=OUT/'build003');p.add_argument('--access-binding',type=Path);p.add_argument('--render-from',type=Path);a=p.parse_args();access=json.loads(a.access_binding.read_bytes()) if a.access_binding else None
 b=render(a.render_from,a.destination,access) if a.render_from else build(a.destination,access)
 print(json.dumps(dict(archive_bytes=b['archive_bytes'],members=len(b['members']),ready_for_root_publication=b['access'] is not None)))
