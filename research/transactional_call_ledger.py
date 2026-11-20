"""Explicit attempt reservations; an unresolved transaction never replays itself."""
import copy
import json
from pathlib import Path
import time
import uuid
from .bounded_evidence_io import write_json


class PendingUnknown(RuntimeError):pass


class CallLedger:
    def __init__(self,folder,caps,writer_identity,*,writer=write_json):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'LEDGER.json';self.lock=self.folder/'WRITER.json'
        self.writer=writer;self.caps=dict(caps);self.closed=False;self.failed=False
        if any(type(n) is not int or n<0 for n in caps.values()):raise ValueError('Integer finite caps required')
        self.token=dict(writer_identity=writer_identity,nonce=uuid.uuid4().hex)
        write_json(self.lock,self.token)
        try:
            if self.path.exists():
                self.state=json.loads(self.path.read_text(encoding='utf-8-sig'))
                if self.state['caps']!=caps:raise ValueError('Frozen caps differ')
                self.failed=any(row['status']!='COMPLETE_CONFIRMED' for row in self.state['transactions'])
            else:
                self.state=dict(schema='call-ledger-v1',caps=dict(caps),next_transaction_id=1,
                    last_committed_transaction_id=0,pending=None,transactions=[],
                    charged={k:0 for k in caps},confirmed={k:0 for k in caps})
                self.writer(self.path,self.state)
        except BaseException:
            self.close();raise

    def reserve(self,amounts,label):
        if self.closed or self.failed:raise RuntimeError('Writer closed or persistence failed')
        if self.state['pending'] is not None:raise PendingUnknown('Unresolved reservation; no automatic replay')
        if not amounts or any(k not in self.caps or type(n) is not int or n<0 for k,n in amounts.items()):raise ValueError('Explicit bounded reservation required')
        if any(self.state['charged'][k]+n>self.caps[k] for k,n in amounts.items()):raise RuntimeError('Budget insufficient before action')
        candidate=copy.deepcopy(self.state);txid=candidate['next_transaction_id'];candidate['next_transaction_id']+=1
        candidate['pending']=dict(id=txid,label=label,reserved=dict(amounts),confirmed={k:0 for k in amounts},status='RESERVED_UNCONFIRMED')
        for k,n in amounts.items():candidate['charged'][k]+=n
        try:self.writer(self.path,candidate,replace=True)
        except BaseException:self.failed=True;raise
        self.state=candidate
        return txid

    def confirm_call(self,key,count=1):
        pending=self.state['pending']
        if pending is None or self.failed or self.closed:raise RuntimeError('No active admitted transaction')
        if type(count) is not int or count<0 or key not in pending['reserved'] or pending['confirmed'][key]+count>pending['reserved'][key]:
            raise RuntimeError('Actual call exceeds pre-reserved transaction')
        pending['confirmed'][key]+=count

    def commit(self,txid,*,complete=True):
        pending=self.state['pending']
        if pending is None or pending['id']!=txid or self.failed:raise PendingUnknown('Wrong/closed transaction; never replay')
        candidate=copy.deepcopy(self.state);row=candidate['pending']
        row['unknown']={k:n-row['confirmed'][k] for k,n in row['reserved'].items()}
        row['status']='COMPLETE_CONFIRMED' if complete and not any(row['unknown'].values()) else 'INCOMPLETE_UNKNOWN'
        for k,n in row['confirmed'].items():candidate['confirmed'][k]+=n
        candidate['transactions'].append(row);candidate['pending']=None
        candidate['last_committed_transaction_id']=txid
        try:self.writer(self.path,candidate,replace=True)
        except BaseException:
            self.failed=True
            # Disk still holds the durable reservation. Never refund or reexecute.
            raise
        self.state=candidate
        if row['status']!='COMPLETE_CONFIRMED':self.failed=True
        return row

    def execute(self,amounts,label,callback):
        txid=self.reserve(amounts,label)
        try:result=callback(self.confirm_call)
        except BaseException:
            self.commit(txid,complete=False)
            raise
        row=self.commit(txid)
        if row['status']!='COMPLETE_CONFIRMED':
            raise PendingUnknown('Callback did not confirm all reserved calls; allowance remains charged')
        return result

    def close(self):
        if self.closed:return
        if self.lock.exists() and json.loads(self.lock.read_text(encoding='utf8'))==self.token:self.lock.unlink()
        self.closed=True
