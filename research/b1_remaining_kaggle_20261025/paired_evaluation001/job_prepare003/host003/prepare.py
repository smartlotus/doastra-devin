"""Actual source bootstrap/full input TAR; no publication/admission fabrication."""
import argparse,json,shutil,tarfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
def pack(folder,path):
 with tarfile.open(path,'x',dereference=True) as t:
  for p in sorted(Path(folder).rglob('*')):
   if p.is_file() and '__pycache__' not in p.parts:t.add(p,arcname=p.relative_to(folder).as_posix(),recursive=False)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
def prepare(packet,dest):
 packet=Path(packet).resolve();dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=False)
 from ..entry import verify_packet
 index_sha=sha(packet/'PACKET_INDEX.json');verify_packet(packet,index_sha)
 source=dest/'source';source.mkdir()
 for p in (packet/'deployment').rglob('*'):
  if p.is_file() and (p.suffix=='.py' or p.relative_to(packet/'deployment').as_posix()=='b1_t1/NAMESPACE.json'):
   target=source/p.relative_to(packet/'deployment');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
 for p in Path(__file__).parent.glob('*.py'):
  target=source/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
 init=Path(__file__).parent.parent/'__init__.py';target=source/init.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(init,target)
 evidence=ROOT/'.runtime/b1_remaining_20261024/integration003/package/evidence'
 (source/'environment').mkdir()
 for name in ('TRAINING_ENVIRONMENT_INPUT.json','NATIVE_ENVIRONMENT_INPUT.json'):shutil.copyfile(evidence/name,source/'environment'/name)
 sourceindex={p.relative_to(source).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(source.rglob('*')) if p.is_file()}
 write(dest/'SOURCE_INDEX.json',sourceindex)
 small=pack(source,dest/'SOURCE.tar');large=pack(packet,dest/'INPUT_PACKET.tar')
 if small['bytes']>32*1024**2:raise ValueError('Original bootstrap32MiB limit exceeded')
 original=read(ROOT/'reports/b1_formal30_20261024/INPUTS_001.json')
 for row in original['t1_sources'].values():
  if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Original T1 host source changed')
 def rel(p):return Path(p).relative_to(ROOT).as_posix()
 draft=dict(status='REAL_LOCAL_ASSETS_PENDING_PROVIDER_PUBLICATION_AND_ROOT_ADMISSION',
  source_packet_path=rel(small['path']),source_packet_sha256=small['sha256'],
  source_index_path=rel(dest/'SOURCE_INDEX.json'),source_index_sha256=sha(dest/'SOURCE_INDEX.json'),
  packet_archive_path=rel(large['path']),packet_archive_sha256=large['sha256'],packet_archive_bytes=large['bytes'],
  packet_index_sha256=index_sha,provider_binding=read(packet/'deployment/manifest.json')['runtime']['b1_provider'],
  provider_seconds=33950,setup_seconds=1800,t1_sources=original['t1_sources'],
  packet_provider=None,runtime_limits=None)
 write(dest/'INPUTS_DRAFT.json',draft)
 result=dict(status=draft['status'],bootstrap=small,packet=large,packet_index_sha256=index_sha,
  inputs_draft=rel(dest/'INPUTS_DRAFT.json'),provider_calls=0,model_calls=0)
 write(dest/'PREPARED.json',result);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--destination',required=True);a=p.parse_args();print(json.dumps(prepare(a.packet,a.destination)))
