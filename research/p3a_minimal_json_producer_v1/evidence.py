"""Explicit single-writer inventory; original JSON transaction API unchanged."""
from pathlib import Path
from contextlib import nullcontext
import hashlib
import json
import os
import shutil
import time
import uuid
from research.matched_labeler import packet

STORE=None


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Inventory:
    def __init__(self,root,cap):
        self.root=Path(root).resolve();self.raw=self.root/'collection';self.cap=cap
        self.sizes={};self.used=0;self.raw_used=0;self.peak_reserved=0;self.scan_s=0.;self.scan_count=0
        self.fail_packet=False;self.fail_commit=False;self.crash_after_reserve=False
        self.reconcile(initial=True)
    def own(self,path):
        p=Path(path).resolve();p.relative_to(self.root);return p
    def capacity(self,temp=0,raw_temp=0):
        if temp<0 or raw_temp<0:raise ValueError('negative temporary reservation')
        peak=self.used+temp+65536 # bounded one-owner lock/control-file allowance
        if peak>self.cap or shutil.disk_usage(self.root).free<2*1024**3+temp:raise RuntimeError('storage/free-floor cap')
        self.peak_reserved=max(self.peak_reserved,peak)
        return dict(total=self.used,raw=self.raw_used)
    def register(self,*paths):
        for path in paths:
            p=self.own(path);old=self.sizes.pop(p,0);new=p.stat().st_size if p.exists() else 0
            self.used+=new-old
            if p.is_relative_to(self.raw):self.raw_used+=new-old
            if p.exists():self.sizes[p]=new
        self.capacity()
    def write(self,path,value,replace=False,**kwargs):
        p=self.own(path);t=time.perf_counter()
        data=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
        if len(data)>8*1024**2:raise RuntimeError('bounded JSON document')
        self.capacity(len(data),len(data) if p.is_relative_to(self.raw) else 0)
        if p.exists() and not replace:raise FileExistsError(p)
        if self.fail_commit and p.name=='LEDGER.json' and value.get('pending') is None and value.get('transactions'):
            raise OSError('CPU-only injected JSON commit failure before replacement')
        p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(temp,p)
        finally:self.register(p,temp)
        if p.name=='LEDGER.json':self.event('json_ledger_write',bytes=len(data),seconds=time.perf_counter()-t)
    def event(self,kind,**values):
        p=self.root/'EVENTS.jsonl';data=(json.dumps(dict(kind=kind,perf=time.perf_counter(),**values),sort_keys=True)+'\n').encode()
        if len(data)>32768:raise RuntimeError('event bound')
        self.capacity(len(data))
        with p.open('ab') as f:f.write(data);f.flush();os.fsync(f.fileno())
        self.register(p)
    def dump(self,path,value):
        path=self.own(path);node,arrays=packet.encode(value)
        bound=sum(a.nbytes+8192 for a in arrays.values())+len(packet.canonical(node).encode())+65536
        self.capacity(bound,bound);began=time.perf_counter()
        if self.fail_packet:
            # Exercise the actual original packet.dump, failing its metadata open
            # after its real archive write. Never enabled by a Native contract.
            from unittest.mock import patch
            real=Path.open;target=path.with_suffix('.json')
            def opened(p,*a,**kw):
                if Path(p)==target:raise OSError('CPU-only injected metadata open failure')
                return real(p,*a,**kw)
            context=patch.object(Path,'open',opened)
        else:context=nullcontext()
        try:
            with context:return packet.dump(path,value)
        finally:
            self.register(path.with_suffix('.npz'),path.with_suffix('.json'))
            self.event('packet',stem=str(path.relative_to(self.root)),reserved_bytes=bound,seconds=time.perf_counter()-began)
    def remove(self,path):
        p=self.own(path);p.unlink();self.register(p)
    def reconcile(self,initial=False):
        began=time.perf_counter();actual={p.resolve():p.stat().st_size for p in self.root.rglob('*') if p.is_file()}
        if not initial and actual!=self.sizes:raise RuntimeError('inventory mismatch/external writer')
        self.sizes=actual;self.used=sum(actual.values());self.raw_used=sum(n for p,n in actual.items() if p.is_relative_to(self.raw))
        self.scan_count+=1;self.scan_s+=time.perf_counter()-began;self.capacity()


def bind(root,cap):
    global STORE
    STORE=Inventory(root,cap);return STORE


def write(path,value,replace=False,**kwargs):
    if STORE is None:raise RuntimeError('No explicit writer')
    return STORE.write(path,value,replace,**kwargs)


def ledger_factory(folder,caps,identity):
    from research.transactional_call_ledger import CallLedger
    folder=Path(folder);STORE.capacity(65536)
    try:return CallLedger(folder,caps,identity,writer=STORE.write)
    finally:STORE.register(folder/'WRITER.json',folder/'LEDGER.json')
