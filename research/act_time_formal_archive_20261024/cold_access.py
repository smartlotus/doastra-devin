"""Reuse formal36 access exchange while restoring inputs at closed boundaries."""
from pathlib import Path
import time
from research.act_time_20261021.formal_access import (
    Worker, BoundaryPause, PROTOCOL, credential, validate_identity, verify_envelope,
)
from research.act_time_20261021.formal_contract import read, file_sha
from research.act_time_20261021.formal_ledger import durable_new


def identity(contract, expected_sha, execution, namespace):
    value=dict(protocol=PROTOCOL, scope_id=contract['task'],
        owner_thread=contract['owner_thread'], contract_sha256=expected_sha,
        data_manifest_sha256=contract['bindings']['data_manifest']['sha256'],
        model_manifest_sha256=contract['bindings']['model_manifest']['sha256'],
        endpoint=execution['endpoint'], notebook_uuid=execution['notebook_uuid'],
        namespace_parent_id=namespace['parent_id'])
    validate_identity(value)
    return value


def active_slot(base, receipt, expected_identity, initial_sha, minimum):
    """Validate the credential actually confirmed by the original host protocol."""
    base=Path(base).resolve()
    if receipt['identity']!=expected_identity or receipt['initial_sha256']!=initial_sha:
        raise ValueError('Access handoff identity differs')
    relative=Path(receipt['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Relative private credential slot required')
    slot=(base/relative).resolve();slot.relative_to((base/'private').resolve())
    credential(slot, receipt['sha256'], minimum)
    rid=receipt['request_id']
    if rid is None:
        if slot!=base/'private/access.json' or receipt['sha256']!=initial_sha:
            raise ValueError('Unexchanged initial slot differs')
    else:
        from research.act_time_20261021.formal_access import request_id
        request_id(rid)
        confirmed=read(base/('CONFIRMED_'+rid+'.json'))
        verify_envelope(confirmed,expected_identity,rid)
        if (confirmed['sha256']!=receipt['sha256'] or Path(confirmed['path']).resolve()!=slot
                or slot.name!='access-'+rid+'-'+receipt['sha256']+'.json'):
            raise ValueError('Confirmed active slot differs')
        host=read(base/('CONFIRM_'+rid+'.json'))
        verify_envelope(host,expected_identity,rid)
        if host['sha256']!=receipt['sha256']:
            raise ValueError('Host confirmation differs')
    return slot


class Boundary:
    def __init__(self,base,identity,auth,probe,*,required_seconds,initial_sha256,
                 worker_factory=Worker,clock=time.time):
        self.base=Path(base).resolve();self.auth=auth;self.identity=identity
        self.required_seconds=required_seconds;self.clock=clock
        self.inflight=False;self.closeout_only=False;self.last=None
        self.initial_sha=initial_sha256
        if Path(auth.path).resolve()!=self.base/'private/access.json':
            raise ValueError('Original initial slot required')
        credential(auth.path,initial_sha256,clock()+60)
        self.worker=worker_factory(self.base,identity,auth,probe,required_seconds=required_seconds)

    def ensure(self):
        if self.inflight:raise RuntimeError('Credential exchange during object IO refused')
        if (self.base/'STOP').exists():raise BoundaryPause('STOP before cold input IO')
        expected=self.initial_sha if self.last is None else self.last['sha256']
        value=credential(self.auth.path,expected,0)
        if value['expires_at_epoch']<self.clock()+self.required_seconds:
            # A separate unit namespace avoids scientific Worker's sequence reset.
            self.last=self.worker.boundary('cold-credential-'+str(self.worker.sequence+1))
            credential(self.auth.path,self.last['sha256'],self.clock()+self.required_seconds)

    def handoff(self):
        self.ensure()
        slot=Path(self.auth.path).resolve()
        receipt=dict(identity=self.identity,initial_sha256=self.initial_sha,
            path=slot.relative_to(self.base).as_posix(),sha256=file_sha(slot),
            request_id=None if self.last is None else self.last['request_id'])
        active_slot(self.base,receipt,self.identity,self.initial_sha,
                    self.clock()+self.required_seconds)
        durable_new(self.base/'COLD_ACCESS_HANDOFF.json',receipt)
        return receipt
