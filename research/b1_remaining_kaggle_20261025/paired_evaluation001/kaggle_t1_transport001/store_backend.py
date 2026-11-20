"""B1 event messages using the caller's original authenticated Store.
The resource owner supplies an existing private store and namespace. No refresh,
namespace creation, provider session, deployment or background work occurs here.
"""
import hashlib,io,json,re
from pathlib import Path
from .contents import CAP
PARENT='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
LINE='b1'
API='https://www.googleapis.com/drive/v3/files'
class Backend:
 def __init__(self,store):
  self.store=store
  self.private=Path(store.private)
  if not self.private.is_dir():raise ValueError('Existing owner-protected Store directory required')
 def key(self,key):
  if not re.fullmatch(r'b1-t1-[0-9a-f]{64}',key):raise ValueError('Exact B1 event key')
  return key
 def put(self,key,raw):
  key=self.key(key)
  if not isinstance(raw,bytes) or not 0<len(raw)<=CAP:raise ValueError('Bounded message')
  sha=hashlib.sha256(raw).hexdigest();source=self.private/(key+'.source')
  # Original Store journals any uncertain PUT. Caller Contents intent also blocks replay.
  with source.open('xb') as stream:stream.write(raw);stream.flush();__import__('os').fsync(stream.fileno())
  proof=self.store.put(source,LINE,key,sha,len(raw))
  if any(proof.get(k)!=v for k,v in dict(parent_id=PARENT,line=LINE,generation=key,sha256=sha,bytes=len(raw),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK').items()) or not proof.get('file_id'):raise ValueError('Original Store full-byte receipt differs')
  return dict(sha256=sha,bytes=len(raw))
 def get(self,key):
  key=self.key(key)
  response=self.store.api.request('GET',API,params={'q':f"'{PARENT}' in parents and trashed = false and name contains '{key}-'",'fields':'nextPageToken,files(id,name,size,parents,appProperties)','pageSize':2,'spaces':'drive'},stream=True)
  raw=bytearray()
  with response:
   for chunk in response.iter_content(8192):
    raw.extend(chunk)
    if len(raw)>CAP:raise ValueError('Bounded mailbox listing')
  page=json.loads(raw)
  if not isinstance(page,dict):raise ValueError('Invalid mailbox listing')
  rows=page.get('files',[])
  if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):raise ValueError('Invalid mailbox listing')
  if page.get('nextPageToken') or len(rows)>1:raise ValueError('Ambiguous immutable mailbox')
  if not rows:raise FileNotFoundError(key)
  row=rows[0];props=row.get('appProperties',{});parents=row.get('parents',[])
  try:size=int(row.get('size',-1))
  except (TypeError,ValueError):size=-1
  sha=props.get('sha256','') if isinstance(props,dict) else ''
  file_id=row.get('id','')
  if (not re.fullmatch('[A-Za-z0-9_-]{1,160}',file_id)
      or not re.fullmatch('[0-9a-f]{64}',sha)
      or row.get('name')!=key+'-'+sha
      or not isinstance(parents,list) or PARENT not in parents
      or not isinstance(props,dict) or props.get('doastra_line')!=LINE
      or not 0<size<=CAP):raise ValueError('Foreign or invalid mailbox metadata')
  output=io.BytesIO();count=self.store.api.verify_bytes(file_id,sha,size,output);data=output.getvalue()
  if count!=size or len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Mailbox provider bytes differ')
  return data
