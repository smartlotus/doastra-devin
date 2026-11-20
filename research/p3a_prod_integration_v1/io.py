"""Single-case writer with explicit writes, temporary reservations and boundary truth."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
from . import packet

STORE=None


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Store:
    def __init__(self,run):
        self.run=Path(run).resolve();self.sizes={};self.used=0;self.peak_reserved=0;self.operations=0
        self.reconcile(initial=True)
    def own(self,path):
        p=Path(path).resolve();p.relative_to(self.run);return p
    def capacity(self,temp=0,raw_temp=0):
        # No recursive scan on operation paths. SQLite max2MiB + journal/locks
        # have an additional4MiB reservation; actual packet bound is separate.
        if temp<0 or raw_temp<0:raise ValueError('negative reservation')
        peak=self.used+temp+4*1024**2
        if peak>16*1024**2 or shutil.disk_usage(self.run).free<2*1024**3+temp:raise RuntimeError('case storage/free-floor cap')
        self.peak_reserved=max(self.peak_reserved,peak);self.operations+=1
        return dict(total=self.used,raw=sum(n for p,n in self.sizes.items() if p.is_relative_to(self.run/'collection')))
    def register(self,*paths):
        for path in paths:
            p=self.own(path);old=self.sizes.pop(p,0);n=p.stat().st_size if p.exists() else 0
            self.used+=n-old
            if p.exists():self.sizes[p]=n
        self.capacity()
    def write(self,path,value,replace=False):
        p=self.own(path);data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
        if len(data)>4*1024**2:raise RuntimeError('bounded JSON size')
        self.capacity(len(data));p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() and not replace:raise FileExistsError(p)
        temp=p.with_name(p.name+'.tmp')
        try:
            with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(temp,p)
        finally:self.register(p,temp)
    def event(self,kind,**value):
        p=self.run/'EVENTS.jsonl';data=(json.dumps(dict(kind=kind,perf=time.perf_counter(),**value),sort_keys=True)+'\n').encode()
        if len(data)>16384:raise RuntimeError('bounded event size')
        self.capacity(len(data))
        with p.open('ab') as f:f.write(data);f.flush();os.fsync(f.fileno())
        self.register(p)
    def dump(self,path,data,fail_after_archive=False):
        node,arrays=packet.encode(data)
        bound=sum(a.nbytes+8192 for a in arrays.values())+len(packet.canonical(node).encode())+65536
        self.capacity(bound,bound);start=time.perf_counter()
        try:return packet.dump(path,data,fail_after_archive=fail_after_archive)
        finally:
            self.register(Path(path).with_suffix('.npz'),Path(path).with_suffix('.json'))
            self.event('packet',stem=str(Path(path).relative_to(self.run)),seconds=time.perf_counter()-start,bound=bound)
    def remove(self,path):
        p=self.own(path);p.unlink();self.register(p)
    def reconcile(self,initial=False):
        actual={p.resolve():p.stat().st_size for p in self.run.rglob('*') if p.is_file()}
        if not initial and actual!=self.sizes:raise RuntimeError('unregistered writer/file growth')
        self.sizes=actual;self.used=sum(actual.values());self.capacity()


def bind(run):
    global STORE
    STORE=Store(run);return STORE


def write(path,value,replace=False,**kwargs):
    if STORE is None:raise RuntimeError('No explicit case writer')
    return STORE.write(path,value,replace)
