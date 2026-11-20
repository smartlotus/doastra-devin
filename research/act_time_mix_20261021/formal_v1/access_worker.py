"""Worker boundary hook inside the existing child, with finite exchange waits."""
import hashlib
import os
from pathlib import Path
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,read,sha
from .access_exchange import worker_offer,worker_confirm,identity


class BoundaryAccess:
    def __init__(self,cfg,run,auth,store,*,sleep=time.sleep,now=time.time):
        self.cfg=cfg;self.run=Path(run);self.auth=auth;self.store=store
        self.sleep=sleep;self.now=now;self.sequence=0
        self.active=Path(cfg['access_path'])
        self.private=self.active.parent
        self.base=Path(cfg['exchange_base'])
        self.base.mkdir(parents=True,exist_ok=True)
        self.private.mkdir(parents=True,exist_ok=True,mode=0o700)
        if os.name!='nt':
            os.chmod(self.private,0o700);os.chmod(self.active,0o600)
        self.expected=dict(endpoint=cfg['endpoint'],contract_sha256=cfg['contract_sha256'],
                           namespace_parent_id='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI')

    def _wait(self,path,request,end):
        while not path.exists():
            if (self.run/'STOP').exists() and not request.get('save_only',False):raise RuntimeError('STOP during closed access exchange')
            if self.now()>=request['deadline_epoch'] or time.monotonic()>=end:
                raise TimeoutError('Closed access exchange expired; no next unit')
            self.sleep(min(1.,max(.01,request['deadline_epoch']-self.now())))
        if self.now()>=request['deadline_epoch']:raise TimeoutError('Late exchange receipt')
        return read(path)

    def boundary(self,event_kind,unit_id,*,save_only=False):
        if type(save_only) is not bool or (save_only and event_kind!='save'):
            raise ValueError('STOP exception is restricted to already-produced output persistence')
        if (self.run/'STOP').exists() and not save_only:raise RuntimeError('STOP before next closed-boundary work unit')
        minimum=self.cfg['next_unit_validity_seconds'][event_kind]
        value=read(self.active)
        # No credential event when the currently active generation covers the
        # next measured unit and its full persistence reserve.
        if value['expires_at_epoch']>=self.now()+minimum:
            return dict(status='CURRENT_ACCESS_VALID')
        self.sequence+=1
        rid=f"{event_kind}_{unit_id}_{self.sequence:04}"
        if any(x in rid for x in ('/','\\',':')):raise ValueError('Portable event id required')
        folder=self.base/rid;folder.mkdir(exist_ok=False)
        deadline=min(self.now()+self.cfg['exchange_timeout_seconds'],
                     value['expires_at_epoch']-self.cfg['save_reserve_seconds'])
        if deadline<=self.now():raise TimeoutError('No access-exchange/persistence reserve')
        end=time.monotonic()+deadline-self.now()
        request=dict(self.expected,request_id=rid,event_kind=event_kind,
                     save_only=save_only,
                     previous_slot_sha256=sha(self.active),minimum=minimum,deadline_epoch=deadline,
                     boundary=dict(unit_id=unit_id,unit_open=False,pending_objects=0,scientific_write_inflight=False))
        request['boundary']['previous_slot_sha256']=request['previous_slot_sha256']
        atomic(folder/'REQUEST.json',request)
        atomic(self.run/'STATE.json',dict(stage='NEED_ACCESS',request_id=rid,unit_id=unit_id),replace=True)
        offer=self._wait(folder/'OFFER.json',request,end)
        private=self.private/('exchange_'+rid)
        def probe(_):
            p=private/'probe.json';atomic(p,dict(request_id=rid,endpoint=request['endpoint'],contract_sha256=request['contract_sha256']))
            return self.store.put(p,'mx01','MX-ACCESS-'+rid,sha(p),p.stat().st_size)
        active=worker_offer(request,offer,request,self.active,self.private/('candidate_'+rid+'.json'),private,probe,now=self.now())
        atomic(folder/'ACTIVE.json',active)
        confirm=self._wait(folder/'CONFIRM.json',request,end)
        terminal=worker_confirm(confirm,request,private)
        atomic(folder/'TERMINAL.json',terminal)
        accepted=self._wait(folder/'ACCEPTED.json',request,end)
        identity(accepted,request)
        if accepted.get('status')!='NEXT_UNIT_ACCESS_READY' or accepted.get('guard_active_sha256')!=active['active_sha256']:
            raise ValueError('Host guard promotion not confirmed')
        atomic(self.run/'STATE.json',dict(stage='ACCESS_CONFIRMED',request_id=rid,unit_id=unit_id),replace=True)
        return accepted
