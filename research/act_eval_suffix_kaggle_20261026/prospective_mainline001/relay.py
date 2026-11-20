"""Transport original mainline files; never change its handshake or Publisher ABI."""
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import time

PARENT='1Ss9vx_ny_PLJc7ZaIiZV7fQJS0HwMaTr'
LINE='mainline'
TIER='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
LIMIT=65536
KEYS={'task_id','endpoint','notebook_uuid','source_packet_sha256'}

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def replace(path,raw):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.relay-pending')
    with tmp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def context_check(context):
    import uuid
    if (set(context)!=KEYS or context['task_id']!='PUSHT-FORMAL-EVAL383-SUFFIX-20261024'
        or not re.fullmatch('[0-9a-f]{64}',context['source_packet_sha256'])
        or not re.fullmatch(r'lotus30/[a-z0-9-]+/version/1',context['endpoint'])
        or str(uuid.UUID(context['notebook_uuid']))!=context['notebook_uuid']):
        raise ValueError('Explicit prospective mainline context required')

class Contents:
    """Original HostBoundary Contents ABI with sequence-scoped immutable Drive files."""
    def __init__(self,store,base,context,sequence=1):
        context_check(context)
        p=PurePosixPath(base)
        if not p.is_absolute() or '..' in p.parts or p.parts[1]!='tmp':raise ValueError('Private /tmp base required')
        self.store,self.base,self.context,self.sequence=store,str(p),context,sequence
        self.sent={}
    def bound(self):
        value=read(Path(self.store.private)/'namespaces.json').get(LINE,{})
        if value!={'id':PARENT,'status':'READY'} or self.store.namespace(LINE)!=PARENT:
            raise ValueError('Existing mainline namespace binding required')
    def relative(self,path):
        p=PurePosixPath(path).relative_to(self.base)
        if '..' in p.parts or not p.parts:raise ValueError('Mailbox escape')
        return p.as_posix()
    def generation(self,path):
        relative=self.relative(path)
        return 'mainline-mailbox-'+digest(dict(context=self.context,base=self.base,sequence=0 if relative=='STOP' else self.sequence,path=relative))[:40]
    def upload(self,source,path):
        self.bound();p=Path(source);h=sha(p);size=p.stat().st_size
        if not 0<size<=LIMIT:raise ValueError('Small envelope required')
        key=self.generation(path)
        if key in self.sent:
            if self.sent[key]!=h:raise ValueError('Immutable mailbox bytes changed')
            return
        # Intent is journaled by original Store; uncertain puts are never retried by this relay.
        self.sent[key]=h
        proof=self.store.put(p,LINE,key,h,size)
        if (proof.get('parent_id')!=PARENT or proof.get('line')!=LINE or proof.get('generation')!=key
            or proof.get('tier')!=TIER or proof.get('sha256')!=h or proof.get('bytes')!=size or not proof.get('file_id')):
            raise ValueError('Exact original Store proof required')
    def download(self,path,target):
        self.bound();generation=self.generation(path)
        response=self.store.api.request('GET','https://www.googleapis.com/drive/v3/files',params={
            'q':f"'{PARENT}' in parents and trashed = false and name contains '{generation}-'",
            'fields':'nextPageToken,files(id,name,size,parents,appProperties)','pageSize':100,'spaces':'drive'})
        try:v=response.json()
        finally:response.close()
        rows=v.get('files',[])
        if v.get('nextPageToken') or len(rows)>1:raise ValueError('Ambiguous mailbox')
        if not rows:raise FileNotFoundError(path)
        row=rows[0];h=row.get('appProperties',{}).get('sha256','');n=int(row.get('size',-1))
        if (not re.fullmatch('[0-9a-f]{64}',h) or row['name']!=generation+'-'+h or PARENT not in row.get('parents',[])
            or row.get('appProperties',{}).get('doastra_line')!=LINE or not 0<n<=LIMIT):raise ValueError('Foreign mailbox metadata')
        raw=io.BytesIO()
        if self.store.api.verify_bytes(row['id'],h,n,raw)!=n or hashlib.sha256(raw.getvalue()).hexdigest()!=h:
            raise ValueError('Mailbox full-byte verification failed')
        if Path(target).exists() and sha(target)==h:return
        replace(target,raw.getvalue())

class WorkerRelay:
    """Mirror original WorkerBoundary files; no protocol replacement or science."""
    def __init__(self,base,contents,allow_drain=False):self.base=Path(base);self.contents=contents;self.last=0;self.published=set();self.allow_drain=allow_drain
    def tick(self):
        if (self.base/'STOP').exists() and not self.allow_drain:return 'STOP'
        stop=self.base/'private/HOST_STOP.json'
        try:self.contents.download(self.contents.base+'/STOP',stop)
        except FileNotFoundError:pass
        else:
            value=read(stop)
            if value.get('stop') is not True or any(value.get(k)!=v for k,v in self.contents.context.items()):raise ValueError('Foreign STOP')
            (self.base/'STOP').touch(exist_ok=True)
            if not self.allow_drain:return 'STOP'
        path=self.base/'ACCESS_REQUEST.json'
        if not path.exists():return 'WAIT'
        v=read(path);rid=v.get('request_id','')
        if not re.fullmatch(r'boundary_[1-9][0-9]*',rid):raise ValueError('Original sequence required')
        if any(v.get(k)!=x for k,x in self.contents.context.items()):raise ValueError('Foreign request')
        if (v.get('complete_object_boundary') is not True or v.get('io_inflight') is not False
            or v.get('compute_inflight') is not False):raise ValueError('Open boundary refused')
        sequence=int(rid[9:])
        if sequence not in (self.last,self.last+1):raise ValueError('Skipped or replayed sequence')
        self.last=sequence;self.contents.sequence=sequence
        remote=lambda name:self.contents.base+'/'+name
        self.contents.upload(path,remote('ACCESS_REQUEST.json'))
        for name in ('ACTIVE_'+rid+'.json','SELECTED_'+rid+'.json'):
            source=self.base/name
            if source.exists() and name not in self.published:
                if name.startswith('ACTIVE_'):
                    if sha(self.base/'private/access.json')!=read(source)['sha256']:raise ValueError('Active projection changed before publication')
                    self.contents.upload(self.base/'private/access.json',remote('private/access.json'))
                self.contents.upload(source,remote(name))
                self.published.add(name)
        for name in ('OFFER_'+rid+'.json','CONFIRM_'+rid+'.json','READY_'+rid+'.json'):
            target=self.base/name
            if target.exists():continue
            pending=self.base/(name+'.relay')
            try:self.contents.download(remote(name),pending)
            except FileNotFoundError:continue
            value=read(pending)
            if value.get('request_id')!=rid or any(value.get(k)!=x for k,x in self.contents.context.items()):raise ValueError('Foreign reply')
            if name.startswith('OFFER_'):
                slot=Path(value['path']).resolve();slot.relative_to((self.base/'private').resolve())
                self.contents.download(value['path'],slot)
                if sha(slot)!=value['sha256']:raise ValueError('Offer slot mismatch')
            replace(target,pending.read_bytes());pending.unlink()
        return 'ACTIVE'
