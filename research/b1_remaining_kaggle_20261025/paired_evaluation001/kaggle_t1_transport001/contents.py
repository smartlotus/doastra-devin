"""Event-scoped immutable Contents ABI for the original B1 T1 protocol.
The injected store owns actual provider access; this module grants no VM admission.
"""
import hashlib,json,os,re,uuid
from pathlib import Path,PurePosixPath
CAP=32768

def digest(raw):return hashlib.sha256(raw).hexdigest()

def durable(path,value):
 raw=(json.dumps(value,sort_keys=True)+'\n').encode();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
 try:
  with tmp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
  os.link(tmp,path)
 finally:tmp.unlink(missing_ok=True)

class Contents:
 """backend.put(key, raw) returns SHA/bytes receipt; backend.get returns verified bytes.
 Every instance is bound to one task, endpoint, notebook UUID and original request.
 Private active slot names are immutable inside that request, not globally reused.
 """
 def __init__(self,backend,private,remote,context,request_id):
  if set(context)!={'task_id','endpoint','notebook_uuid','source_packet_sha256'}:raise ValueError('Exact context fields')
  if context['task_id']!='B1-PAIRED-EVAL-20261027' or not context['endpoint']:raise ValueError('Task endpoint')
  uuid.UUID(context['notebook_uuid'])
  if not re.fullmatch('[0-9a-f]{64}',context['source_packet_sha256']):raise ValueError('Source SHA')
  if not re.fullmatch('data_renew_[0-9]{3}|qualification_renewal',request_id):raise ValueError('Original event name')
  root=PurePosixPath(remote)
  if not root.is_absolute() or '..' in root.parts:raise ValueError('Remote base')
  self.backend,self.private,self.remote=backend,Path(private),root
  self.context,self.rid=dict(context),request_id
  self.private.mkdir(parents=True,exist_ok=True)
 def key(self,path):
  if '\\' in str(path):raise ValueError('POSIX path required')
  p=PurePosixPath(path)
  if '..' in p.parts:raise ValueError('Traversal')
  rel=p.relative_to(self.remote).as_posix();rid=self.rid
  names={f'T1_{k}_{rid}.json' for k in ('REQUEST','OFFER','ACTIVE','CONFIRM')}
  names|={f'private/T1_TERMINAL_{rid}.json','private/access.json'}
  if rel not in names and not re.fullmatch('private/access.offer.'+re.escape(rid)+r'\.[0-9a-f]{64}\.json',rel):raise ValueError('Not an original event object')
  raw=json.dumps(dict(context=self.context,request_id=rid,path=rel),sort_keys=True).encode()
  return 'b1-t1-'+digest(raw)
 def upload(self,source,path):
  raw=Path(source).read_bytes();key=self.key(path)
  if not 0<len(raw)<=CAP:raise ValueError('Small original protocol object only')
  ident=dict(sha256=digest(raw),bytes=len(raw));done=self.private/(key+'.receipt.json');intent=self.private/(key+'.intent.json')
  if done.exists():
   if json.loads(done.read_bytes())!=ident:raise ValueError('Immutable object changed')
   return
  durable(intent,ident) # Existing uncertain intent refuses another PUT.
  receipt=self.backend.put(key,raw)
  if receipt!=ident:raise ValueError('Provider full readback differs')
  durable(done,ident)
 def download(self,path,target):
  raw=self.backend.get(self.key(path))
  if not isinstance(raw,bytes) or not 0<len(raw)<=CAP:raise ValueError('Bounded verified bytes required')
  p=Path(target);p.parent.mkdir(parents=True,exist_ok=True)
  if p.is_symlink() or p.parent.is_symlink():raise ValueError('No linked destination')
  if p.exists():
   if p.read_bytes()!=raw:raise ValueError('Existing event bytes differ')
   return
  tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.pending')
  try:
   with tmp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   os.link(tmp,p)
  finally:tmp.unlink(missing_ok=True)
