"""Explicit production CallLedger API over the frozen SQLite candidate."""
import json
import time
from pathlib import Path
from research.p3a_cpu_repair_v2 import Ledger
from . import io


class CallLedger:
    def __init__(self,folder,caps,writer_identity):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True);self.path=self.folder/'calls.db'
        io.STORE.capacity(4*1024**2);self.db=Ledger(self.path,caps);self.caps=caps;self.current=None;self.closed=False
        if self.db.pending:
            ident=self.db.pending[0];row=self.db.db.execute('SELECT reserved,confirmed FROM tx WHERE id=?',(ident,)).fetchone()
            self.current=dict(id=ident,reserved=json.loads(row[0]),confirmed=json.loads(row[1] or '{}'))
        io.STORE.register(self.path,self.path.with_suffix('.writer'))
    @property
    def failed(self):return bool(self.db.pending) and self.current is None or bool(getattr(self,'error',False))
    @property
    def state(self):return dict(pending=self.current,charged=dict(self.db.charged),confirmed=dict(self.db.confirmed))
    def reserve(self,amounts,label):
        if self.closed or self.current or self.failed:raise RuntimeError('UNKNOWN/closed reservation; no replay')
        io.STORE.capacity(4*1024**2);t=time.perf_counter();ident=self.db.reserve(amounts)
        self.current=dict(id=ident,label=label,reserved=dict(amounts),confirmed={k:0 for k in amounts})
        io.STORE.register(self.path,self.path.with_name(self.path.name+'-journal'))
        io.STORE.event('reserve',transaction_id=ident,label=label,reserved=amounts,seconds=time.perf_counter()-t)
        if getattr(io.STORE,'crash_after_reserve',False):
            io.write(io.STORE.run/'READY_AFTER_RESERVE.json',dict(transaction_id=ident,science=False))
            while True:time.sleep(.1)
        return ident
    def confirm_call(self,key,count=1):
        if self.current is None or self.failed or type(count) is not int or count<0 or key not in self.current['reserved']:raise RuntimeError('invalid confirmation')
        if self.current['confirmed'][key]+count>self.current['reserved'][key]:raise RuntimeError('confirmation over reservation')
        self.current['confirmed'][key]+=count
    def commit(self,ident,complete=True):
        if not self.current or self.current['id']!=ident:raise RuntimeError('transaction identity')
        io.STORE.capacity(4*1024**2);t=time.perf_counter();actual=dict(self.current['confirmed'])
        if not complete and actual==self.current['reserved']:raise RuntimeError('explicit incomplete cannot be silently complete')
        try:self.db.commit(ident,actual,inject_failure=getattr(io.STORE,'fail_commit',False))
        except BaseException:self.error=True;raise
        finally:io.STORE.register(self.path,self.path.with_name(self.path.name+'-journal'))
        io.STORE.event('commit',transaction_id=ident,actual=actual,seconds=time.perf_counter()-t)
        self.current=None if not self.db.pending else self.current
        if self.db.pending:self.error=True
    def close(self):
        if self.closed:return
        # Full history export ONLY at completed unit/session closure, never hot path.
        rows=[]
        for ident,reserved,confirmed,status in self.db.db.execute('SELECT id,reserved,confirmed,status FROM tx ORDER BY id'):
            r=json.loads(reserved);c=json.loads(confirmed or '{}')
            rows.append(dict(id=ident,reserved=r,confirmed=c,unknown={k:v-c.get(k,0) for k,v in r.items()},status='COMPLETE_CONFIRMED' if status=='COMPLETE' else 'INCOMPLETE_UNKNOWN'))
        io.write(self.folder/'LEDGER.json',dict(schema='prod-integration-sqlite-export-v1',pending=self.current,charged=self.db.charged,confirmed=self.db.confirmed,transactions=rows))
        self.db.close();io.STORE.register(self.path,self.path.with_suffix('.writer'));self.closed=True
