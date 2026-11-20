"""One-shot bounded exact artifact acquisition; never installs packages."""
from pathlib import Path, PurePosixPath
import hashlib,json,shutil,time,urllib.request,tarfile
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/b1_second_task_20261029/smol_runtime088'
TARGET=ROOT/'.runtime/smol_runtime088'
def sha(b): return hashlib.sha256(b).hexdigest()
def write(n,v): (OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def main():
 p=json.loads((OUT/'PLAN.json').read_text()); floor=p['limits']['local_floor_bytes']; before=shutil.disk_usage(ROOT).free
 assert before>floor+p['limits']['new_download_bytes']+32*1024*1024
 assert not (ROOT/'STOP').exists()
 wheel=ROOT/p['transformers_reuse']; a=p['artifacts'][0]; b=wheel.read_bytes(); assert len(b)==a['bytes'] and sha(b)==a['sha256']
 rows=[dict(a,path=str(wheel.relative_to(ROOT)),mode='reused_read_only')]
 deadline=time.monotonic()+180; start=time.monotonic(); total=0
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kwargs): raise RuntimeError('redirect denied')
 opener=urllib.request.build_opener(NoRedirect)
 for a in p['artifacts'][1:]:
  assert not (ROOT/'STOP').exists(); assert shutil.disk_usage(ROOT).free>floor+a['bytes']
  request=urllib.request.Request(a['url'],method='GET')
  with opener.open(request,timeout=max(1,min(60,deadline-time.monotonic()))) as response:
   assert response.status==200 and response.url==a['url']
   if response.headers.get('Content-Length'): assert int(response.headers['Content-Length'])==a['bytes']
   target=TARGET/a['filename']; h=hashlib.sha256(); count=0
   with target.open('xb') as f:
    while True:
     assert time.monotonic()<deadline
     chunk=response.read(min(65536,a['bytes']+1-count))
     if not chunk: break
     count+=len(chunk); total+=len(chunk); assert count<=a['bytes'] and total<=4194304
     h.update(chunk); f.write(chunk)
   assert count==a['bytes'] and h.hexdigest()==a['sha256']
  rows.append(dict(a,path=str(target.relative_to(ROOT)),mode='GET_once_verified'))
  write('ACQUISITION.json',dict(artifacts=rows,download_bytes=total,elapsed_seconds=time.monotonic()-start,free_before=before,free_after=shutil.disk_usage(ROOT).free))
 archive=TARGET/p['artifacts'][-1]['filename']
 with tarfile.open(archive,'r:gz') as t:
  members=t.getmembers(); assert len(members)<1000
  for m in members:
   parts=PurePosixPath(m.name).parts
   assert parts and parts[0]=='docopt-0.6.2' and '..' not in parts and not PurePosixPath(m.name).is_absolute() and '\\' not in m.name
   assert m.isfile() or m.isdir(); assert m.size<1048576
  assert sum(m.size for m in members)<4*1048576
  setup=t.extractfile('docopt-0.6.2/setup.py').read()
  write('ARCHIVE_INSPECTION.json',dict(safe_paths=True,regular_files_and_directories_only=True,members=[dict(name=m.name,bytes=m.size,type=str(m.type)) for m in members],setup_py_sha256=sha(setup),setup_py=setup.decode()))
 print(json.dumps(dict(status='ACQUIRED_AND_ARCHIVE_INSPECTED',download_bytes=total)))
if __name__=='__main__': main()
