"""Isolated candidate only: exact storage inventory, durable bounded ledger,
receipt-last terminal publication and a public CPU fakeworker lifecycle.
Never imported by any frozen scientific worker.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Inventory:
    """Single-writer owned tree; initial full truth scan and explicit growth.

    Atomic temporary bytes are reserved before writing, and every deletion is
    reconciled explicitly. External writer is outside this candidate's scope.
    """
    def __init__(self,folder,cap):
        self.folder=Path(folder).resolve();self.cap=cap
        self.sizes={p.resolve():p.stat().st_size for p in self.folder.rglob('*') if p.is_file()}
        self.used=sum(self.sizes.values());self.reserved=0
    def check(self,amount):
        if amount<0 or self.used+self.reserved+amount>self.cap:raise RuntimeError('output cap')
    def record(self,path):
        path=Path(path).resolve();path.relative_to(self.folder)
        size=path.stat().st_size;self.used+=size-self.sizes.get(path,0);self.sizes[path]=size
        if self.used>self.cap:raise RuntimeError('unadmitted output growth')
    def remove(self,path):
        path=Path(path).resolve();path.relative_to(self.folder)
        path.unlink();self.used-=self.sizes.pop(path)
    def reconcile(self):
        actual={p.resolve():p.stat().st_size for p in self.folder.rglob('*') if p.is_file()}
        if actual!=self.sizes:raise RuntimeError('inventory drift')
        return self.used


class Ledger:
    """SQLite FULL synchronous commits; one outstanding precharged call.

    No scientific callback is executed here. A caller may only execute AFTER
    reserve commits, and unresolved reservations are never refunded/replayed.
    """
    def __init__(self,path,caps):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=self.path.with_suffix('.writer');self.token=str(os.getpid())
        with self.lock.open('x') as f:f.write(self.token)
        try:
            self.db=sqlite3.connect(self.path,timeout=.05,isolation_level=None)
            self.db.execute('PRAGMA journal_mode=DELETE');self.db.execute('PRAGMA synchronous=FULL');self.db.execute('PRAGMA max_page_count=512')
            self.db.execute('CREATE TABLE IF NOT EXISTS tx(id INTEGER PRIMARY KEY,reserved TEXT NOT NULL,confirmed TEXT,status TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
            old=self.db.execute("SELECT value FROM meta WHERE key='caps'").fetchone()
            if old and old[0]!=canonical(caps):raise ValueError('caps drift')
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('caps',?)",(canonical(caps),));self.caps=caps
            self.charged,self.confirmed,self.pending=self.snapshot()
        except BaseException:self.close();raise
    def snapshot(self):
        charged={k:0 for k in self.caps};confirmed={k:0 for k in self.caps};pending=[]
        for ident,amounts,actual,status in self.db.execute('SELECT id,reserved,confirmed,status FROM tx ORDER BY id'):
            for k,v in json.loads(amounts).items():charged[k]+=v
            for k,v in json.loads(actual or '{}').items():confirmed[k]+=v
            if status!='COMPLETE':pending.append(ident)
        return charged,confirmed,pending
    def reserve(self,amounts):
        if self.pending:raise RuntimeError('UNKNOWN no replay')
        if not amounts or any(k not in self.caps or type(v) is not int or v<0 for k,v in amounts.items()):raise ValueError('bounded counts required')
        if any(self.charged[k]+v>self.caps[k] for k,v in amounts.items()):raise RuntimeError('call cap')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            ident=self.db.execute("INSERT INTO tx(reserved,confirmed,status) VALUES(?,'{}','RESERVED')",(canonical(amounts),)).lastrowid
            self.db.execute('COMMIT')
        except BaseException:self.db.execute('ROLLBACK');raise
        for k,v in amounts.items():self.charged[k]+=v
        self.pending=[ident];return ident
    def commit(self,ident,actual,*,inject_failure=False):
        if self.pending!=[ident]:raise RuntimeError('wrong transaction')
        row=self.db.execute('SELECT reserved FROM tx WHERE id=?',(ident,)).fetchone();reserved=json.loads(row[0])
        if any(k not in reserved or type(v) is not int or v<0 or v>reserved[k] for k,v in actual.items()):raise ValueError('invalid confirmed counters')
        complete=all(actual.get(k,0)==v for k,v in reserved.items())
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('UPDATE tx SET confirmed=?,status=? WHERE id=?',(canonical(actual),'COMPLETE' if complete else 'UNKNOWN',ident))
            if inject_failure:raise OSError('injected commit failure')
            self.db.execute('COMMIT')
        except BaseException:self.db.execute('ROLLBACK');raise
        for k,v in actual.items():self.confirmed[k]+=v
        self.pending=[] if complete else [ident]
    def seed(self,rows):
        if self.db.execute('SELECT COUNT(*) FROM tx').fetchone()[0]:raise RuntimeError('seed only empty fixture')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.executemany("INSERT INTO tx(id,reserved,confirmed,status) VALUES(?,?,?,'COMPLETE')",[(x['id'],canonical(x['reserved']),canonical(x['confirmed'])) for x in rows]);self.db.execute('COMMIT')
        except BaseException:self.db.execute('ROLLBACK');raise
        self.charged,self.confirmed,self.pending=self.snapshot()
    def close(self):
        if hasattr(self,'db'):self.db.close()
        if self.lock.exists() and self.lock.read_text()==self.token:self.lock.unlink()


def atomic(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('xb') as f:f.write(canonical(value).encode());f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def finalize(folder,*,inject=None):
    """Invoked while writer lease held. Receipt is the only success authority."""
    folder=Path(folder)
    atomic(folder/'budget.json',dict(status='FINALIZING',pending=None))
    if inject=='before_result':raise OSError('injected result publication failure')
    atomic(folder/'result.json',dict(status='COMPLETE',scientific=False))
    atomic(folder/'cleanup.json',dict(status='CLOSED_NO_NATIVE'))
    atomic(folder/'budget.json',dict(status='COMPLETE',pending=None))
    if inject=='before_receipt':raise OSError('injected receipt publication failure')
    atomic(folder/'complete.json',{name:sha(folder/(name+'.json')) for name in ('budget','result','cleanup')})


def legacy_completion(folder):
    folder=Path(folder)
    if (folder/'writer.lock').exists():raise RuntimeError('writer active')
    value=json.loads((folder/'complete.json').read_text())
    for name,h in value.items():
        if sha(folder/(name+'.json'))!=h:raise ValueError('completion drift')
    return True


def completion(folder):
    folder=Path(folder)
    if (folder/'writer.lock').exists():raise RuntimeError('writer active')
    value=json.loads((folder/'complete.json').read_text(encoding='utf8'))
    required={'budget','result','cleanup'}
    if type(value) is not dict or set(value)!=required:raise ValueError('receipt keys')
    data={}
    for name in required:
        h=value[name]
        if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('hash format')
        path=folder/(name+'.json')
        if sha(path)!=h:raise ValueError('completion drift')
        data[name]=json.loads(path.read_text(encoding='utf8'))
        if type(data[name]) is not dict:raise ValueError('document type')
    if data['budget'].get('status')!='COMPLETE' or 'pending' not in data['budget'] or data['budget']['pending'] is not None:raise ValueError('budget incomplete')
    if data['result'].get('status')!='COMPLETE' or data['result'].get('scientific') is not False:raise ValueError('result incomplete')
    if data['cleanup'].get('status')!='CLOSED_NO_NATIVE':raise ValueError('cleanup incomplete')
    return True


def reconcile_counters(used,charged,direct):
    if set(used)!=set(charged)|set(direct) or set(charged)&set(direct):raise ValueError('counter partition')
    if any(used[k]!=v for k,v in {**charged,**direct}.items()):raise ValueError('counter drift')


def fake(folder,resume=False,crashpoint=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'writer.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    ledger=None
    try:
        state=json.loads((folder/'state.json').read_text()) if (folder/'state.json').exists() else dict(status='PREPARED',cursor=0)
        if (resume and state['status']!='PAUSED') or (not resume and state['status']!='PREPARED'):raise RuntimeError('exact entry state')
        ledger=Ledger(folder/'calls.db',dict(controls=2))
        if ledger.pending:raise RuntimeError('UNKNOWN no replay')
        ident=ledger.reserve(dict(controls=1))
        if crashpoint:
            atomic(folder/'ready.json',dict(pid=os.getpid(),point='durable reservation',transaction=ident))
            while True:time.sleep(.1)
        ledger.commit(ident,dict(controls=1));state['cursor']+=1
        state['status']='COMPLETE' if resume else 'PAUSED';atomic(folder/'state.json',state)
        if resume:finalize(folder)
    finally:
        if ledger:ledger.close()
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['start','resume','crash']);p.add_argument('--folder',required=True);a=p.parse_args()
    fake(a.folder,resume=a.action=='resume',crashpoint=a.action=='crash')


if __name__=='__main__':main()
