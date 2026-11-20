"""Durable phase proofs and one live writer; no cloud API or computation here."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import uuid
from research.pi0_min_train_20261021.core import sha,read
from research.pi0_min_train_20261021.science_next.durable import write
from research.pi0_min_train_20261021.science_train_v1.state import REAL,SYNTHETIC


@contextmanager
def writer(root,identity):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'WRITER.lock').open('a+b') as f:
        if f.seek(0,2)==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write(root/('OWNER_'+uuid.uuid4().hex+'.json'),dict(pid=os.getpid(),epoch=time.time(),identity=identity,
                  authority='OS_LOCK_HELD; record PID alone is not ownership proof'))
            yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)


class Proofs:
    def __init__(self,root,identity,provider,kind=REAL):
        self.root=Path(root).resolve();self.identity=identity;self.provider=provider;self.kind=kind
        if kind not in (REAL,SYNTHETIC) or provider.execution_kind!=kind:raise ValueError('Provider execution kind differs')
        self.tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK' if kind==REAL else 'SYNTHETIC_LOCAL_COPY_SHA256'

    def checked_file(self,path):
        p=Path(path).resolve();p.relative_to(self.root)
        if any(part.startswith('.') for part in p.relative_to(self.root).parts):raise ValueError('Private file excluded')
        return p

    def publish(self,path,role):
        p=self.checked_file(path);digest=sha(p);size=p.stat().st_size
        result=self.provider.commit(p,role)
        if result['tier']!=self.tier or result['sha256']!=digest or result['bytes']!=size:
            raise ValueError('Full-byte provider readback required')
        if self.kind==REAL and (result.get('line')!='pi0' or not result.get('file_id') or not result.get('parent_id')):
            raise ValueError('Actual pi0 provider namespace/object required')
        return dict(path=p.relative_to(self.root).as_posix(),sha256=digest,bytes=size,provider=result)

    def validate_files(self,items):
        for item in items:
            p=self.checked_file(self.root/item['path']);remote=item['provider']
            if (sha(p)!=item['sha256'] or p.stat().st_size!=item['bytes']
                or remote['sha256']!=item['sha256'] or remote['bytes']!=item['bytes']
                or remote['tier']!=self.tier):raise ValueError('Durable file/provider binding differs')
            if self.kind==REAL and (remote.get('line')!='pi0' or not remote.get('file_id') or not remote.get('parent_id')):
                raise ValueError('Provider namespace/object missing')

    def close_phase(self,name,files,result):
        directory=self.root/name
        closed=directory/'LOCAL_CLOSED.json'
        if closed.exists():
            if read(closed)!=dict(identity=self.identity,execution_kind=self.kind,result=result):
                raise ValueError('Prior closed phase differs')
        else:write(closed,dict(identity=self.identity,execution_kind=self.kind,result=result))
        records=[self.publish(p,'phase_evidence') for p in [*files,closed]]
        receipt=dict(status='PHASE_COMMITTED',identity=self.identity,execution_kind=self.kind,files=records,result=result)
        write(directory/'COMMITTED.json',receipt)
        return self.load_phase(name)

    def load_phase(self,name):
        receipt=read(self.root/name/'COMMITTED.json')
        if (receipt['status']!='PHASE_COMMITTED' or receipt['identity']!=self.identity
            or receipt['execution_kind']!=self.kind):raise ValueError('Phase identity differs')
        self.validate_files(receipt['files'])
        return receipt['result']

    def unit(self,directory,expected):
        directory=self.checked_file(directory)
        r=read(directory/'RESULT.json');closed=read(directory/'CLOSED.json')
        if (closed['result_sha256']!=sha(directory/'RESULT.json') or closed['status']!=r['status']
            or any(r.get(k)!=v for k,v in expected.items())):raise ValueError('Unit CLOSED or scientific identity differs')
        if r['status'] not in ('VALID_SUCCESS','VALID_FAILURE','INVALID') or r.get('pending_native_transaction') is not None:
            raise ValueError('UNKNOWN/unclosed native unit cannot advance phase')
        receipt=directory/'PROVIDER_COMMITTED.json'
        if not receipt.exists():
            items=[self.publish(directory/n,'evaluation_unit') for n in ('RESULT.json','CLOSED.json','EVENTS.jsonl')]
            write(receipt,dict(identity=self.identity,execution_kind=self.kind,files=items))
        saved=read(receipt)
        if saved['identity']!=self.identity or saved['execution_kind']!=self.kind:raise ValueError('Unit provider identity differs')
        self.validate_files(saved['files'])
        return r

    def reconcile_phase(self,name):
        """Persistence-only recovery: no callback, model, native or optimizer entry."""
        directory=self.root/name
        if (directory/'COMMITTED.json').exists():return self.load_phase(name)
        pending=read(directory/'PERSISTENCE_SET.json');closed=read(directory/'LOCAL_CLOSED.json')
        if closed['identity']!=self.identity or closed['execution_kind']!=self.kind:raise ValueError('Wrong closed recovery identity')
        for item in pending:
            if sha(self.checked_file(self.root/item['path']))!=item['sha256']:raise ValueError('Pending local bytes changed')
        return self.close_phase(name,[self.root/x['path'] for x in pending],closed['result'])

    def seal(self,name,files,result):
        directory=self.root/name
        write(directory/'PERSISTENCE_SET.json',[dict(path=self.checked_file(p).relative_to(self.root).as_posix(),sha256=sha(p)) for p in files])
        return self.close_phase(name,files,result)
