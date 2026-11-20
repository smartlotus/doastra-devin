"""Offline docopt build in owned directory, then validate wheel closure."""
from pathlib import Path
import ast,base64,csv,email,hashlib,io,json,os,shutil,subprocess,sys,tarfile,zipfile,importlib.metadata as metadata
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'reports/b1_second_task_20261029/smol_runtime088'; RT=ROOT/'.runtime/smol_runtime088'
def sha(b): return hashlib.sha256(b).hexdigest()
def write(n,v): (OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def main():
 p=json.loads((OUT/'PLAN.json').read_text()); inspect=json.loads((OUT/'ARCHIVE_INSPECTION.json').read_text()); a=p['artifacts'][-1]
 assert not (ROOT/'STOP').exists(); assert shutil.disk_usage(ROOT).free>3221225472+32*1048576
 archive=RT/a['filename']; assert sha(archive.read_bytes())==a['sha256']
 with tarfile.open(archive) as t:
  assert sha(t.extractfile('docopt-0.6.2/setup.py').read())==inspect['setup_py_sha256']
  for m in t.getmembers():
   dest=RT/'source'/m.name
   assert dest.resolve().is_relative_to((RT/'source').resolve())
   if m.isdir(): dest.mkdir(parents=True,exist_ok=True)
   else:
    assert m.isfile(); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(t.extractfile(m).read())
 cwd=RT/'source/docopt-0.6.2'; dist=RT/'wheels'; dist.mkdir(); temp=RT/'tmp'; temp.mkdir()
 guard="import socket,runpy,sys; deny=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network denied in offline build')); socket.socket=deny; socket.create_connection=deny; sys.argv=['setup.py','bdist_wheel','--universal','--dist-dir',sys.argv[1]]; runpy.run_path('setup.py',run_name='__main__')"
 cmd=[sys.executable,'-B','-c',guard,str(dist)]
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PIP_NO_INDEX='1',TMP=str(temp),TEMP=str(temp))
 tools={n:metadata.version(n) for n in ['setuptools','wheel']}
 write('BUILD_PLAN.json',dict(source_sha256=a['sha256'],setup_sha256=inspect['setup_py_sha256'],python=sys.version,executable=sys.executable,tools=tools,command=cmd,cwd=str(cwd.relative_to(ROOT)),network='socket creation denied; no pip/no dependency install'))
 r=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True,timeout=60)
 write('BUILD.json',dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,tools=tools,command=cmd)); assert r.returncode==0
 wheel=dist/'docopt-0.6.2-py2.py3-none-any.whl'; assert wheel.is_file()
 originals=json.loads((OUT/'ACQUISITION.json').read_text())['artifacts'][:3]
 rows=[dict(x) for x in originals]+[dict(name='docopt',version='0.6.2',filename=wheel.name,path=str(wheel.relative_to(ROOT)),bytes=wheel.stat().st_size,sha256=sha(wheel.read_bytes()),source_sha256=a['sha256'],mode='built_offline')]
 validation=[]
 for x in rows:
  path=ROOT/x['path']; raw=path.read_bytes(); assert len(raw)==x['bytes'] and sha(raw)==x['sha256']
  with zipfile.ZipFile(path) as z:
   assert z.testzip() is None; names=z.namelist(); assert len(names)==len(set(names))
   assert all(not n.startswith(('/', '\\')) and '..' not in Path(n).parts for n in names)
   mn=[n for n in names if n.endswith('.dist-info/METADATA')]; assert len(mn)==1
   msg=email.message_from_bytes(z.read(mn[0])); assert msg['Name'].lower()==x['name'] and msg['Version']==x['version']
   rec=[n for n in names if n.endswith('.dist-info/RECORD')]; assert len(rec)==1; seen=set()
   for n,h,s in csv.reader(io.StringIO(z.read(rec[0]).decode())):
    assert n in names and n not in seen; seen.add(n)
    if n==rec[0]: assert h=='' and s==''; continue
    b=z.read(n); assert int(s)==len(b); alg,digest=h.split('=',1); assert alg=='sha256'; assert base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()==digest
   assert seen==set(n for n in names if not n.endswith('/'))
   py=[n for n in names if n.endswith('.py')]
   for n in py: compile(z.read(n),n,'exec',dont_inherit=True)
   validation.append(dict(name=x['name'],record_entries=len(seen),syntax_files=len(py),metadata=dict(name=msg['Name'],version=msg['Version'],requires_dist=msg.get_all('Requires-Dist',[])),wheel=z.read(mn[0].replace('METADATA','WHEEL')).decode(),passed=True))
 write('ARTIFACTS.json',dict(schema='smol-runtime088-four-artifact-closure-v1',artifacts=rows,base_manifest_sha256=json.loads((ROOT/'reports/b1_second_task_20261029/smol_runtime085/CONTRACT.json').read_text())['frozen_environment_manifest_sha256'],scope='Four overlay additions only; frozen cloud base must be separately restored. No full environment/runtime/model/training qualification.'))
 write('VERIFICATION.json',dict(status='PASS',wheels=validation,free_after=shutil.disk_usage(ROOT).free,no_install=True,model=False,training=False,native=False,cloud=False))
 print(json.dumps(dict(status='FOUR_ARTIFACT_CLOSURE_VERIFIED',docopt_sha256=rows[-1]['sha256'],docopt_bytes=rows[-1]['bytes'])))
if __name__=='__main__': main()
