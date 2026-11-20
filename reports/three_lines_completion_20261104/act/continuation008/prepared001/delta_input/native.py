"""Explicit ACT026 local durability revision. Never represents a Drive receipt."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

STATUS = 'LOCAL_FSYNC_PENDING_KAGGLE_TERMINAL_PUBLICATION'
COMMIT = 'NATIVE_COMMIT.json'
FILES = ('OPEN.json','OPEN_NATIVE.json','INITIAL.json','INITIAL_PIXELS.npz',
         'TRAJECTORY.json','EVENTS.jsonl','PIXELS.npz','RESULT.json','RESULT_NATIVE.json')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def sync_directory(path):
    if os.name != 'nt':
        fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
def save(path,value):
    from research.pusht_formal_eval_20261024.ledger import durable_new
    durable_new(path,value);sync_directory(Path(path).parent)
def proof(path,kind,unit):
    path=Path(path)
    # The writer fsyncs before publishing this proof.  Opening a completed
    # artifact read-only and calling fsync is rejected by Windows (EBADF),
    # which would turn a valid local result into a false persistence failure.
    return dict(status=STATUS,provider_output_verified=False,kind=kind,unit=unit,
                sha256=sha(path),bytes=path.stat().st_size)
def validate_proof(value,path,kind,unit):
    expected=proof(path,kind,unit)
    if value!=expected: raise ValueError('Exact local fsync proof differs')
    if any(k in value for k in ('tier','file_id','provider')):raise ValueError('Native proof cannot be a provider receipt')
    return value

class EpisodePublisher:
    def __init__(self,ledger): self.ledger=ledger
    def publish_open(self,path,unit):
        d=self.ledger.directory(unit['id'])
        if Path(path).resolve()!=(d/'OPEN.json').resolve():raise ValueError('Exact OPEN required')
        if read(path)!=dict(unit=unit['id'],contract_sha256=self.ledger.identity,status='OPEN'):raise ValueError('OPEN identity differs')
        return proof(path,'OPEN',unit['id'])
    def publish_unit(self,folder,unit):
        d=self.ledger.directory(unit['id'])
        if Path(folder).resolve()!=d.resolve():raise ValueError('Exact episode directory required')
        validate_proof(read(d/'OPEN_NATIVE.json'),d/'OPEN.json','OPEN',unit['id'])
        # All scientific artifacts are flushed before the result proof is returned.
        # Each artifact is written with durable_new (or an explicit writable
        # fsync for binary arrays) before this method is reached.  Do not call
        # fsync on read-only handles here: Windows rejects that operation.
        sync_directory(d)
        return proof(d/'RESULT.json','RESULT',unit['id'])

def validate_commit(folder,contract,unit):
    """Full-byte local replay protection; terminal acceptance is a separate step."""
    d=Path(folder);r=read(d/COMMIT)
    if (d/'COMMIT.json').exists() or (d/'PROVIDER.json').exists() or (d/'OPEN_PROVIDER.json').exists():
        raise ValueError('Native evidence must not fabricate original provider/COMMIT files')
    if (r.get('schema')!='ACT026_NATIVE_LOCAL_COMMIT_V1' or r.get('status')!=STATUS
        or r.get('provider_output_verified') is not False or r.get('unit')!=unit
        or r.get('contract_sha256')!=digest(contract) or set(r.get('files',{}))!=set(FILES)):
        raise ValueError('Native commit identity/inventory differs')
    for name,h in r['files'].items():
        if Path(name).name!=name or sha(d/name)!=h:raise ValueError('Native committed bytes differ')
    if read(d/'OPEN.json')!=dict(unit=unit,contract_sha256=digest(contract),status='OPEN'):raise ValueError('Native OPEN differs')
    validate_proof(read(d/'OPEN_NATIVE.json'),d/'OPEN.json','OPEN',unit)
    validate_proof(read(d/'RESULT_NATIVE.json'),d/'RESULT.json','RESULT',unit)
    row=read(d/'RESULT.json')
    registered=next(v for v in contract['units'] if v['id']==unit)
    if (any(row.get(k)!=v for k,v in registered.items()) or row.get('outcome')!=r['outcome']
        or row.get('success')!=(r['outcome']=='SUCCESS') or r['row']!=dict(row,status=r['outcome'])
        or r['outcome'] not in ('SUCCESS','FAILURE','INVALID_INITIAL')):raise ValueError('Native result identity differs')
    c=row['counters'];n=row['steps'];trajectory=read(d/'TRAJECTORY.json')
    expected=dict(control_entered=n,control_returned=n,physics_reserved=50*n,physics_returned=50*n,
                  served_action=n,query_entered=(n+5)//6,query_returned=(n+5)//6)
    if type(n) is not int or not 0<=n<=1000 or any(c.get(k,0)!=v for k,v in expected.items()):raise ValueError('Original action/query/physics budget differs')
    if (trajectory['counters']!=c or len(trajectory['actions'])!=n or len(trajectory['states'])!=n+1
        or len(trajectory['predictions'])!=(n+5)//6):raise ValueError('Native trajectory differs')
    reached=lambda s:s['dxy']<=.015 and s['yaw_error_deg']<=5
    states=trajectory['states']
    if (row['initial_sha256']!=digest(read(d/'INITIAL.json')) or states[0]!=read(d/'INITIAL.json')):raise ValueError('Initial state differs')
    if r['outcome']=='FAILURE' and (n!=1000 or any(reached(s) for s in states)):raise ValueError('Measured failure requires original full horizon')
    if r['outcome']=='SUCCESS' and (not reached(states[-1]) or any(reached(s) for s in states[:-1]) or row['truncated']):raise ValueError('First pose reach differs')
    if r['outcome']=='INVALID_INITIAL' and (n!=0 or not reached(states[0])):raise ValueError('Invalid initial differs')
    return r

def ledger_class():
    # Call only after frontier.install has installed its explicit partial-recovery view.
    from research.act_continuation_20261027.recovery351.adapter import RecoveryLedger,validate_scope
    from research.pusht_formal_eval_20261024.ledger import Ledger
    class NativeLedger(RecoveryLedger):
        def __init__(self,*args,**kwargs):
            self.native_units={}
            super().__init__(*args,**kwargs)
            for unit in list(self.units):
                if (self.directory(unit)/COMMIT).exists():
                    self.native_units[unit]=validate_commit(self.directory(unit),self.contract,unit)
            # Original evaluate/core read COMMIT for execution units. Native commits
            # are retained in a distinct inherited view, never renamed COMMIT.
            self.units={u:v for u,v in self.units.items() if u not in self.native_units}
        def directory(self,unit):
            if unit not in self.all_units:raise ValueError('Unregistered384 unit')
            return self.folder/'episodes'/digest(unit)
        def state(self,unit):
            d=self.directory(unit)
            if (d/COMMIT).exists():
                r=validate_commit(d,self.contract,unit);self.native_units[unit]=r;return r['outcome']
            return super().state(unit)
        def open(self,unit):
            if validate_scope(self.scope,self.evidence)!=self.scope_sha:raise ValueError('Frozen scope changed')
            candidate=self.next_unit()
            if candidate is None or candidate['id']!=unit:raise ValueError('Exact next unit required')
            spent=dict(controls=0,physics_steps=0,neural_queries=0)
            for u in list(self.units)+list(self.native_units)+list(getattr(self,'partial_recoveries',{})):
                if self.state(u) in ('SUCCESS','FAILURE','INVALID_INITIAL'):
                    d=self.directory(u)
                    record=(validate_commit(d,self.contract,u) if (d/COMMIT).exists() else
                            read(d/('PARTIAL_BATCH_RECOVERY.json' if u in getattr(self,'partial_recoveries',{}) else 'COMMIT.json')))
                    for k,c in (('controls','control_entered'),('physics_steps','physics_reserved'),('neural_queries','query_entered')):spent[k]+=record['row']['counters'].get(c,0)
            if any(spent[k]+cap>self.scope['budget'][k] for k,cap in (('controls',1000),('physics_steps',50000),('neural_queries',167))):raise ValueError('Remaining whole-case science budget')
            if not self.scope['cpu_only'] and not self.scope['started_wall']<=time.time()<self.scope['started_wall']+self.scope['budget']['wall_seconds']:raise ValueError('Finite wall deadline')
            Ledger.open(self,unit);sync_directory(self.directory(unit))
        def commit(self,unit,outcome,row,files):
            d=self.directory(unit)
            if unit not in self.units or self.state(unit)!='UNKNOWN_OPEN_NO_REPLAY':raise ValueError('Original native OPEN required')
            if set(files)!=(set(FILES)-{'OPEN.json'}):raise ValueError('Exact native evidence files required')
            value=dict(schema='ACT026_NATIVE_LOCAL_COMMIT_V1',status=STATUS,provider_output_verified=False,
                       unit=unit,contract_sha256=self.identity,outcome=outcome,row=dict(row,status=outcome),
                       files={n:sha(d/n) for n in FILES})
            # Validate on a staging view before atomically publishing the commit.
            validate_proof(read(d/'OPEN_NATIVE.json'),d/'OPEN.json','OPEN',unit)
            validate_proof(read(d/'RESULT_NATIVE.json'),d/'RESULT.json','RESULT',unit)
            if read(d/'RESULT.json')!=row:raise ValueError('Exact result required')
            save(d/COMMIT,value);validate_commit(d,self.contract,unit)
            self.native_units[unit]=value;self.units.pop(unit)
        def inherited_rows(self):
            return super().inherited_rows()+[dict(unit=u,kind='ACT026_NATIVE_LOCAL_COMMIT_V1',outcome=r['outcome'],provider_output_verified=False) for u,r in self.native_units.items()]
        def summary(self):
            value=super().summary();value.update(native_local_commits=list(self.native_units),native_persistence_status=STATUS,provider_output_verified=False)
            return value
    return NativeLedger

def install_preload():
    from research.act_continuation_20261027.recovery351 import adapter
    NativeLedger=ledger_class()
    def preload(root,scope,target,*,runtime=None):
        evidence=adapter.Evidence(root,scope['inheritance']);frozen=copy.deepcopy(scope);identity=adapter.validate_scope(frozen,evidence)
        target=Path(target).resolve();target.relative_to(Path(root).resolve())
        def factory(folder,contract):
            if Path(folder).resolve()!=target or digest(frozen)!=identity:raise ValueError('Owned native evaluation target differs')
            evidence.unchanged()
            return NativeLedger(folder,contract,scope=frozen,evidence=evidence,runtime=runtime)
        ledger=factory(target,evidence.value['contract']);ledger.next_unit();return ledger,factory
    adapter.preload=preload
    # core imports preload at module level; bind the explicit revised implementation.
    from research.act_continuation_20261027.recovery351.worker002 import core
    core.preload=preload
    return NativeLedger

def qualify(root,contract,decision,output,models,scope,qualifier=None):
    if qualifier is None:
        from research.pusht_formal_eval_20261024.qualify import qualify as qualifier
    revision=scope.get('native_persistence_revision',{})
    before=revision.get('qualification_queries_before')
    if type(before) is not int or before<56 or revision.get('qualification_query_cap')!=4:raise ValueError('Explicit cumulative qualification before/cap required')
    out=Path(output);path=out/'QUALIFICATION_NATIVE.json';directory=out/'qualification'
    if path.exists():
        r=read(path)
        if (r.get('qualification_queries_before')!=before or r.get('qualification_query_cap')!=4
            or r['contract_sha256']!=digest(contract) or r['decision_sha256']!=digest(decision)
            or r['deployment_identity']!=scope['deployment_identity'] or r['continuation_id']!=scope['continuation_id']
            or r['files']!={p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*') if p.is_file()}):raise ValueError('Native qualification identity/bytes differ')
        return r
    if directory.exists():raise ValueError('Unresolved qualification must not replay')
    result=qualifier(root,contract,decision,directory,models)
    if (result.get('status')!='FOUR_MODEL_NATIVE_PREFIX_PASS' or result.get('counts')!=dict(query_entered=4,query_returned=4,served_action=4)
        or result.get('contract_sha256')!=digest(contract) or result.get('decision_sha256')!=digest(decision)):raise ValueError('Original four-model qualification required')
    r=dict(status=STATUS,provider_output_verified=False,qualification_queries_before=before,qualification_query_cap=4,contract_sha256=digest(contract),decision_sha256=digest(decision),
           deployment_identity=scope['deployment_identity'],continuation_id=scope['continuation_id'],
           files={p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*') if p.is_file()})
    save(path,r);return r
