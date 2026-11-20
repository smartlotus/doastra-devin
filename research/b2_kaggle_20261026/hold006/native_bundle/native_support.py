"""Bounded journal, storage and native-call hooks for the new Oracle package."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def encoded(value):return (json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')


class Store:
    def __init__(self,root,cap=512*1024**2,floor=2*1024**3):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.cap,self.floor=cap,floor
        self.total=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
    def path(self,name):
        p=(self.root/name).resolve()
        if self.root not in p.parents:raise ValueError('Outside scoped run')
        return p
    def check(self,extra=0):
        if self.total+extra>self.cap or shutil.disk_usage(self.root).free-extra<self.floor:raise RuntimeError('STORAGE_CAP')
    def write(self,name,data,replace=False):
        p=self.path(name);p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() and not replace:raise FileExistsError(p)
        if not isinstance(data,bytes):data=encoded(data)
        self.check(len(data));old=p.stat().st_size if p.exists() else 0
        tmp=p.with_name(p.name+'.pending')
        with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p);self.total+=len(data)-old
    def append(self,name,value):
        b=encoded(value);self.check(len(b));p=self.path(name);p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('ab') as f:f.write(b);f.flush();os.fsync(f.fileno())
        self.total+=len(b)


class Journal:
    """Precharge a bounded call group; a torn or unfinished group forbids replay."""
    def __init__(self,store,caps):
        self.store,self.caps=store,dict(caps)
        self.charged=dict.fromkeys(caps,0);self.actual=dict.fromkeys(caps,0)
        self.cursor=0;self.current=None;self.unknown=False
        p=store.path('CALLS.jsonl')
        if p.exists():
            rows=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
            for row in rows:
                if row['kind']=='reserve':
                    if self.current is not None:raise ValueError('Nested saved reservation')
                    self.current=row;self.cursor=row['id']
                    for k,v in row['caps'].items():self.charged[k]+=v
                elif row['kind']=='finish':
                    if self.current is None or row['id']!=self.current['id']:raise ValueError('Journal ordering')
                    for k,v in row['actual'].items():
                        if type(v) is not int or not 0<=v<=self.current['caps'].get(k,0):raise ValueError('Journal counter mismatch')
                        self.actual[k]+=v
                    self.unknown|=row['status']=='UNKNOWN';self.current=None
                else:raise ValueError('Unknown journal row')
            if self.current is not None or self.unknown:raise RuntimeError('UNKNOWN_GROUP_NO_REPLAY')
            if any(self.charged[k]>caps[k] for k in caps):raise ValueError('Saved cap exceeded')
    def hit(self,key,n=1):
        if self.current is None or type(n) is not int or n<0:raise RuntimeError('Unreserved protected call')
        v=self.current['counts'].get(key,0)+n
        if v>self.current['caps'].get(key,0):raise RuntimeError('Protected call exceeded '+key)
        self.current['counts'][key]=v
    @contextmanager
    def group(self,label,limits,known=()):
        if self.current is not None:raise RuntimeError('Nested call group')
        for k,v in limits.items():
            if k not in self.caps or type(v) is not int or v<0 or self.charged[k]+v>self.caps[k]:raise RuntimeError('CAP_'+k)
        self.cursor+=1
        row={'kind':'reserve','id':self.cursor,'label':label,'caps':limits}
        self.store.append('CALLS.jsonl',row)
        for k,v in limits.items():self.charged[k]+=v
        self.current={**row,'counts':{}}
        status='OK'
        try:yield
        except BaseException as e:
            status='KNOWN_REJECT' if isinstance(e,known) else 'UNKNOWN'
            self.unknown|=status=='UNKNOWN'
            raise
        finally:
            counts=self.current['counts']
            self.store.append('CALLS.jsonl',{'kind':'finish','id':self.cursor,'actual':counts,'status':status})
            for k,v in counts.items():self.actual[k]+=v
            self.current=None
    def state(self):return {'charged':self.charged,'confirmed':self.actual,'cursor':self.cursor,'unknown':self.unknown}


class NativeHooks:
    """Process-local wrappers leave the original environment source unchanged."""
    def __init__(self,mj,journal):
        self.mj,self.journal=mj,journal;self.original={}
    def __enter__(self):
        mj,j=self.mj,self.journal
        for name,key in [('mj_step','mj_step'),('mj_forward','mj_forward'),('mj_jacSite','mj_jacSite'),('mj_resetData','mj_resetData'),('mj_getState','mj_getState')]:
            fn=getattr(mj,name);self.original[name]=fn
            def wrapped(*a,_fn=fn,_key=key,**kw):j.hit(_key);return _fn(*a,**kw)
            setattr(mj,name,wrapped)
        cls=mj.MjModel;self.original['MjModel']=cls
        class Model:
            @staticmethod
            def from_xml_string(*a,**kw):j.hit('sim_model_allocations');return cls.from_xml_string(*a,**kw)
        mj.MjModel=Model
        data=mj.MjData;self.original['MjData']=data
        def Data(*a,**kw):j.hit('persistent_MjData_allocations');return data(*a,**kw)
        mj.MjData=Data
        renderer=mj.Renderer;self.original['Renderer']=renderer
        class Renderer:
            def __init__(self,*a,**kw):j.hit('renderer_allocations');self.impl=renderer(*a,**kw)
            def update_scene(self,*a,**kw):j.hit('renderer_update_scene');return self.impl.update_scene(*a,**kw)
            def render(self,*a,**kw):j.hit('RGB_render_calls');return self.impl.render(*a,**kw)
            def close(self):j.hit('renderer_close');return self.impl.close()
        mj.Renderer=Renderer
        return self
    def __exit__(self,*_):
        for k,v in self.original.items():setattr(self.mj,k,v)


def alive(token):
    import psutil
    try:return abs(psutil.Process(token['pid']).create_time()-token['created'])<.01
    except (psutil.NoSuchProcess,KeyError):return False


def claim(path,token):
    """Hard link publishes complete bytes and refuses an existing owner."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.claim-'+str(os.getpid())+'-'+str(time.time_ns()))
    try:
        with tmp.open('xb') as f:f.write(encoded(token));f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def release(path,token):
    p=Path(path)
    if p.exists() and read(p)==token:p.unlink()
