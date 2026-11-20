"""MX credential events advanced by the existing host observation loop."""
import hashlib
import json
from pathlib import Path
import re
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,read,sha
from research.act_time_mix_20261021.formal_v1.access_exchange import credential,host_promote,identity

PRODUCER_SHA='cb8c41dd80020f90d889d0fbacdf0ca6a85e5ff2adb61b041ec3fa9c866b2492'
CANONICAL='.runtime/drive_transport_20261021/private/short/access-mx01.json'


class Exchange:
    def __init__(self,root,config,contents,producer,verify_probe,acl,*,now=time.time,qualification=False):
        self.root=Path(root).resolve();self.c=config;self.contents=contents
        self.producer=producer;self.verify_probe=verify_probe;self.acl=acl;self.now=now
        self.private=Path(config['host_private']);self.guard=Path(config['guard_active_path'])
        self.private.resolve().relative_to(self.root);self.guard.resolve().relative_to(self.root)
        existed=self.private.exists()
        self.private.mkdir(parents=True,exist_ok=True);acl(self.private,create=not existed)
        acl(self.guard.parent);acl(self.guard)
        self.events={};self.failed=False;self.sequence=0;self.qualification=qualification
        self.registration=read(config['registration_path'])
        if self.registration.get('execution_contract_sha256')!=config['contract_sha256']:
            raise ValueError('Producer registration belongs to another execution contract')
        self.expected=dict(endpoint=config['endpoint'],contract_sha256=config['contract_sha256'],
                           namespace_parent_id='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI')
        if self.registration['producer_sha256']!=PRODUCER_SHA:
            raise ValueError('Final S producer must be bound')
        if not qualification:
            if self.guard.resolve()!=(self.root/self.registration['owner_private_active_path']).resolve():
                raise ValueError('Guard active file differs from registered owner-private path')
            source=self.root/'research/mx_formal_archive_20261024/access_producer.py'
            if sha(source)!=PRODUCER_SHA:raise ValueError('S producer bytes changed')
        producer.validate_registration(self.registration)

    def _fetch(self,remote):
        self.sequence+=1;p=self.private/f'read_{self.sequence:05}.json'
        self.contents.download(remote,str(p));self.acl(p)
        return p

    def _send(self,value,local,remote):
        atomic(local,value);self.contents.upload(str(local),remote)
        check=self._fetch(remote)
        if sha(check)!=sha(local):raise ValueError('Exact Contents JSON roundtrip differs')

    def _live(self,request):
        expected=dict(self.expected,request_id=request['request_id'],previous_slot_sha256=sha(self.guard))
        identity(request,expected)
        if request['boundary']['previous_slot_sha256']!=request['previous_slot_sha256']:
            raise ValueError('Producer and worker previous active identities differ')
        if request['deadline_epoch']<=self.now():raise TimeoutError('Worker access event expired')
        if request['deadline_epoch']>read(self.guard)['expires_at_epoch']-self.c['save_reserve_seconds']:
            raise ValueError('Request consumes original save reserve')
        if request['minimum']!=self.c['next_unit_validity_seconds'][request['event_kind']]:
            raise ValueError('Unregistered next-unit validity')

    def tick(self,state):
        if self.failed:raise RuntimeError('Failed exchange cannot replay')
        if state.get('stage')!='NEED_ACCESS':return 'NO_EVENT'
        rid=state.get('request_id')
        if not isinstance(rid,str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}',rid):raise ValueError('Exact event id required')
        remote=self.c['remote_exchange_base'].rstrip('/')+'/'+rid
        try:
            if rid not in self.events:
                request=read(self._fetch(remote+'/REQUEST.json'));self._live(request)
                folder=self.private/rid;folder.mkdir(exist_ok=False);self.acl(folder,create=True)
                atomic(folder/'EVENT_INTENT.json',request)
                receipt=self.producer.export_mx01(folder/'S_AUDIT.json',registration=self.registration,
                    boundary=request['boundary'],request_id=rid,event_kind=request['event_kind'],
                    minimum=request['minimum'],force_refresh=False,route_mode=self.c['route_mode'])
                if receipt.get('status')!='MX01_ACCESS_V1_READY':raise RuntimeError('S export did not reach READY')
                self._live(request)
                canonical=self.root/CANONICAL
                if Path(receipt['access_path']).resolve()!=canonical.resolve():raise ValueError('Unexpected canonical source')
                raw=canonical.read_bytes()
                expiry=credential(raw,receipt['access_sha256'],receipt['access_bytes'],request['minimum'],self.now())
                if expiry!=receipt['expires_at_epoch']:raise ValueError('S receipt expiry differs')
                candidate=folder/'candidate.json'
                with candidate.open('xb') as out:
                    out.write(raw);out.flush();__import__('os').fsync(out.fileno())
                self.acl(candidate)
                target=self.c['remote_private'].rstrip('/')+'/candidate_'+rid+'.json'
                self.contents.upload(str(candidate),target)
                if sha(self._fetch(target))!=sha(candidate):raise ValueError('Candidate Contents readback differs')
                offer=dict(request,candidate_sha256=sha(candidate),candidate_bytes=len(raw),expires_at_epoch=expiry)
                self._send(offer,folder/'OFFER.json',remote+'/OFFER.json')
                self.events[rid]=dict(request=request,offer=offer,folder=folder,stage='WAIT_ACTIVE')
                return 'OFFERED'
            event=self.events[rid];request=event['request'];folder=event['folder']
            if event['stage']=='DONE':return 'ALREADY_CONFIRMED'
            self._live(request)
            if event['stage']=='WAIT_ACTIVE':
                try:active=read(self._fetch(remote+'/ACTIVE.json'))
                except FileNotFoundError:return 'WAIT_WORKER_ACTIVE'
                identity(active,request)
                if any(active.get(k)!=event['offer'].get(k) for k in event['offer']):raise ValueError('Worker ACTIVE differs from offer')
                if active.get('status')!='ACTIVE_PENDING_CONTROLLER_CONFIRM' or active['active_sha256']!=event['offer']['candidate_sha256']:
                    raise ValueError('Worker active identity differs')
                proof=active['probe']
                if proof.get('parent_id')!=request['namespace_parent_id'] or proof.get('line')!='mx01' or not 0<proof.get('bytes',0)<=8192:
                    raise ValueError('Exact tiny MX provider probe required')
                if self.verify_probe(proof)!=proof['bytes']:raise ValueError('Independent probe incomplete')
                actual=self._fetch(self.c['remote_active_path'])
                credential(actual.read_bytes(),active['active_sha256'],active['candidate_bytes'],request['minimum'],self.now())
                event.update(active=active,actual=actual,probe=dict(proof))
                self._send(dict(active,status='CONTROLLER_CONFIRM'),folder/'CONFIRM.json',remote+'/CONFIRM.json')
                event['stage']='WAIT_TERMINAL'
                return 'CONFIRMED_WAIT_TERMINAL'
            try:terminal=read(self._fetch(remote+'/TERMINAL.json'))
            except FileNotFoundError:return 'WAIT_WORKER_TERMINAL'
            def same_probe(value):
                if value!=event['probe']:raise ValueError('Terminal provider probe changed')
                return event['probe']['bytes']
            result=host_promote(request,event['active'],terminal,event['actual'],self.guard,same_probe,self.acl,now=self.now())
            self._send(dict(request,**result),folder/'ACCEPTED.json',remote+'/ACCEPTED.json')
            event['stage']='DONE'
            return 'ACTIVE_CONFIRMED'
        except BaseException:
            self.failed=True
            raise
