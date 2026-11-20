"""Recovery controls scoped to the readout experiment. No launch side effects."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

class Incomplete(RuntimeError): pass
class PauseRequested(RuntimeError): pass
class IdentityDrift(RuntimeError): pass

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def verify_sources(mapping):
    for path,expected in mapping.items():
        if sha(path)!=expected:raise IdentityDrift(f'identity changed: {path}')

class Ledger:
    """One persisted budget owner; reservations survive interruption, never refund UNKNOWN."""
    def __init__(self,path,contract,clock=time.monotonic):
        self.path=Path(path);self.contract=contract;self.clock=clock;self.anchor=clock();self.stage=None
        if self.path.exists():
            self.state=json.loads(self.path.read_text(encoding='utf8'))
            if self.state['contract_sha256']!=contract['contract_sha256']:raise IdentityDrift('ledger contract changed')
        else:
            self.state=dict(contract_sha256=contract['contract_sha256'],spent_s=dict(contract['prior_stage_charge_upper_s']),
                used=dict(contract['prior_counter_charge_upper']),reservations=[],closed_units=[],status='PREPARED')
            atomic(self.path,self.state)
    def persist(self):atomic(self.path,self.state)
    def tick(self):
        now=self.clock();dt=max(0,now-self.anchor);self.anchor=now
        if self.stage is not None:self.state['spent_s'][self.stage]+=dt
        self.persist()
    def enter(self,stage):
        self.tick();self.stage=stage;self.check_caps()
    def check_caps(self):
        spent=self.state['spent_s']
        if any(spent[k]>=v for k,v in self.contract['stage_caps_s'].items()) or sum(spent.values())>=self.contract['total_activity_cap_s']:
            self.state['status']='INCOMPLETE_BUDGET';self.persist();raise Incomplete('activity cap; no stage borrowing')
        for key,cap in self.contract['counter_caps'].items():
            if self.state['used'][key]>cap:raise Incomplete(f'counter exceeded: {key}')
    def reserve(self,key,counts):
        self.tick();self.check_caps()
        if key in self.state['closed_units'] or any(v['key']==key for v in self.state['reservations']):raise IdentityDrift('duplicate unit reservation')
        for k,v in counts.items():
            if v<0 or self.state['used'][k]+v>self.contract['counter_caps'][k]:raise Incomplete(f'insufficient remaining {k}')
        for k,v in counts.items():self.state['used'][k]+=v
        self.state['reservations'].append(dict(key=key,counts=counts,status='UNKNOWN_UNTIL_COMMIT'))
        self.persist()
    def commit(self,key,actual):
        reservation=next(v for v in self.state['reservations'] if v['key']==key)
        if any(actual[k]>v or actual[k]<0 for k,v in reservation['counts'].items()):raise Incomplete('actual exceeded reservation')
        # Only measured successful commits release unused reservation, interrupted units retain their whole charge.
        for k,v in reservation['counts'].items():self.state['used'][k]-=v-actual[k]
        self.state['reservations'].remove(reservation);self.state['closed_units'].append(key);self.tick()
    def safe_point(self,stop_paths,save_complete_state):
        self.tick()
        if any(Path(p).exists() for p in stop_paths):
            save_complete_state();self.state['status']='PAUSED';self.persist();raise PauseRequested('STOP at safe unit boundary')
        try:self.check_caps()
        except Incomplete:
            save_complete_state();raise

def require_storage(roots,output_cap,free_floor,reserved_temp_peak,free_override=None):
    used=sum(p.stat().st_size for root in roots for p in ([Path(root)] if Path(root).is_file() else Path(root).rglob('*')) if p.is_file())
    free=shutil.disk_usage(roots[0]).free if free_override is None else free_override
    if used+reserved_temp_peak>output_cap or free<free_floor+reserved_temp_peak:
        raise Incomplete('insufficient space for persistent output plus simultaneous temporary checkpoint')
    return dict(used_bytes=used,reserved_temp_peak=reserved_temp_peak,free_bytes=free)
