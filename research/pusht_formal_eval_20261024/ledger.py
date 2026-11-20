"""Fixed384 single-writer episode ledger; unresolved OPEN is never replayed."""
import hashlib
import json
import os
import uuid
from pathlib import Path
from .design import matrix


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())


def durable_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    try:
        with pending.open('x',encoding='utf8') as stream:
            json.dump(value,stream,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.link(pending,path)  # Atomic no-overwrite publication on the same filesystem.
    finally:
        if pending.exists():pending.unlink()


class Ledger:
    def __init__(self,folder,contract):
        if (contract.get('status')!='FROZEN_MODEL_INPUTS_BOUND' or contract.get('units')!=matrix()
                or contract.get('max_controls')!=1000 or contract.get('success_rule')!='FIRST_POSE_REACH_DXY_LE015_YAW_LE5'
                or contract.get('inference_seed_formula')!='root+1000000+7101'):
            raise ValueError('Explicit frozen384 native contract required')
        if set(contract.get('model_bindings',{}))!={'24_7101','96_7101','24_7102','96_7102'}:
            raise ValueError('All four model bindings required')
        for key,value in contract['model_bindings'].items():
            dose,seed=map(int,key.split('_'))
            if any(value.get(k)!=v for k,v in dict(model_id=key,dose=dose,seed=seed,step=5000).items()):
                raise ValueError('Registered final5000 model binding differs')
            for name in ('checkpoint_sha256','tensor_fingerprint','normalization_sha256'):
                if not isinstance(value.get(name),str) or len(value[name])!=64:raise ValueError('Actual model hash binding required')
        self.folder=Path(folder);self.contract=contract;self.identity=digest(contract)
        self.units={v['id']:v for v in matrix()};self.folder.mkdir(parents=True,exist_ok=True)
        path=self.folder/'CONTRACT.json'
        if path.exists():
            if read(path)!=contract:raise ValueError('Original episode contract differs')
        else:durable_new(path,contract)

    def directory(self,unit):
        if unit not in self.units:raise ValueError('Unregistered384 episode')
        return self.folder/'episodes'/digest(unit)

    def state(self,unit):
        d=self.directory(unit)
        if (d/'COMMIT.json').exists():
            receipt=read(d/'COMMIT.json')
            if (receipt['contract_sha256']!=self.identity or receipt['unit']!=unit
                    or not (d/'OPEN.json').exists() or read(d/'OPEN.json')!=dict(unit=unit,contract_sha256=self.identity,status='OPEN')):
                raise ValueError('Original OPEN/COMMIT identity differs')
            for name,sha in receipt['files'].items():
                if Path(name).name!=name or file_sha(d/name)!=sha:raise ValueError('Committed episode bytes differ')
            if receipt['outcome'] not in ('SUCCESS','FAILURE','INVALID_INITIAL'):raise ValueError('Invalid committed outcome')
            return receipt['outcome']
        return 'UNKNOWN_OPEN_NO_REPLAY' if (d/'OPEN.json').exists() else 'NOT_RUN'

    def open(self,unit):
        if self.state(unit)!='NOT_RUN':raise ValueError('Previously opened episode cannot replay')
        durable_new(self.directory(unit)/'OPEN.json',dict(unit=unit,contract_sha256=self.identity,status='OPEN'))

    def commit(self,unit,outcome,row,files):
        if self.state(unit)!='UNKNOWN_OPEN_NO_REPLAY':raise ValueError('Original OPEN required')
        if outcome not in ('SUCCESS','FAILURE','INVALID_INITIAL'):raise ValueError('Unknown is not a measured failure')
        if any(row.get(k)!=v for k,v in self.units[unit].items()):raise ValueError('Episode result identity differs')
        if row.get('success')!=(outcome=='SUCCESS'):raise ValueError('Success flag differs')
        d=self.directory(unit)
        if not {'RESULT.json','PROVIDER.json','OPEN_PROVIDER.json'}<=set(files):raise ValueError('Durable OPEN and result evidence required')
        for name in files:
            if Path(name).name!=name:raise ValueError('Local evidence filename required')
        for name in ('PROVIDER.json','OPEN_PROVIDER.json'):
            value=read(d/name)
            if value.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not value.get('file_id'):
                raise ValueError('Provider proof missing')
        if read(d/'RESULT.json')!=row:raise ValueError('Result receipt differs')
        durable_new(d/'COMMIT.json',dict(unit=unit,contract_sha256=self.identity,outcome=outcome,
            row=dict(row,status=outcome),files={n:file_sha(d/n) for n in files}))

    def summary(self):
        rows=[dict(v,status=self.state(k)) for k,v in self.units.items()]
        return dict(contract_sha256=self.identity,denominator=384,independent_roots=48,rows=rows,
            counts={s:sum(r['status']==s for r in rows) for s in ('SUCCESS','FAILURE','INVALID_INITIAL','UNKNOWN_OPEN_NO_REPLAY','NOT_RUN')})

    def next_unit(self):
        rows=self.summary()['rows']
        if any(r['status']=='UNKNOWN_OPEN_NO_REPLAY' for r in rows):raise ValueError('Unresolved OPEN; no replay or silent skip')
        return next((self.units[r['id']] for r in rows if r['status']=='NOT_RUN'),None)
