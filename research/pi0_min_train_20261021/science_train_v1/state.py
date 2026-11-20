"""Fixed250 state identities and immutable local/provider checkpoint transactions."""
import hashlib
import json
import math
import os
from pathlib import Path
from research.pi0_min_train_20261021.core import sha, read
from research.pi0_min_train_20261021.science_next.durable import write

REAL = 'REAL_PI0_COMMON96'
SYNTHETIC = 'SYNTHETIC_INTERFACE_ONLY'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def learning_rate(update):
    if type(update) is not int or not 1 <= update <= 250:
        raise ValueError('Fixed250 one-based optimizer update required')
    return 2.5e-5*update/25 if update<=25 else 2.5e-6+.5*(2.5e-5-2.5e-6)*(1+math.cos(math.pi*(update-25)/225))


def validate(payload, identity, kind):
    if kind not in (REAL,SYNTHETIC) or payload.get('execution_kind')!=kind:
        raise ValueError('Synthetic and real state must never be interchangeable')
    if payload.get('schema')!='pi0.common96.fullstate.v1' or payload.get('identity')!=identity:
        raise ValueError('Full-state scientific/data/statistics/source identity differs')
    step=payload['step']
    if type(step) is not int or not 0<=step<=250:
        raise ValueError('Invalid fixed-budget step')
    if payload['schedule']!=dict(total_updates=250,next_update=step+1,
            next_lr=learning_rate(step+1) if step<250 else None):
        raise ValueError('Schedule boundary mismatch')
    if payload['counts']!={'updates':step,'forwards':step,'backwards':step,'sampled_windows':step}:
        raise ValueError('Effective1 counters differ')
    if payload['boundary']!='OPTIMIZER_RETURNED_GRADIENTS_CLEARED' or payload['accumulation']!=1:
        raise ValueError('Not a complete optimizer boundary')
    if payload['data_state']['manifest_sha256']!=identity['data_manifest_sha256']:
        raise ValueError('Sampler manifest differs')
    if sum(payload['data_state']['sampler']['exposure'])!=step:
        raise ValueError('Sample exposure differs from completed updates')
    if sum(payload['data_state']['sampler']['condition_exposure'])!=step:
        raise ValueError('Condition exposure differs from completed updates')
    required={'parameters','parameter_order','optimizer','rng','frozen_hashes','precision','scaler'}
    if not required<=payload['backend'].keys():raise ValueError('Incomplete backend state')
    return payload


class Checkpoints:
    """Provider object is the already pinned pi0 Storage, never a second uploader."""
    def __init__(self,root,identity,kind,provider):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.identity,self.kind,self.provider=identity,kind,provider
        if getattr(provider,'execution_kind',None)!=kind:
            raise ValueError('Provider mode must match real or explicit synthetic run')

    def save(self,payload,label):
        import torch
        validate(payload,self.identity,self.kind)
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in label):
            raise ValueError('Unsafe checkpoint label')
        path=self.root/(label+'.pt');temp=self.root/(label+'.pending')
        if path.exists() or temp.exists():raise FileExistsError('Generation retained; no overwrite')
        with temp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        validate(torch.load(temp,map_location='cpu',weights_only=False),self.identity,self.kind)
        os.link(temp,path);temp.unlink()
        write(path.with_suffix('.LOCAL.json'),dict(step=payload['step'],identity=self.identity,
              execution_kind=self.kind,sha256=sha(path),bytes=path.stat().st_size))
        return self.finish(path)

    def finish(self,path):
        """Retry persistence of existing exact bytes only; never run an optimizer."""
        path=Path(path).resolve();path.relative_to(self.root.resolve())
        local=read(path.with_suffix('.LOCAL.json'))
        if (local['identity']!=self.identity or local['execution_kind']!=self.kind or
                local['sha256']!=sha(path) or local['bytes']!=path.stat().st_size):
            raise ValueError('Pending checkpoint identity/bytes changed')
        receipt_path=path.with_suffix('.COMMITTED.json')
        if receipt_path.exists():return self.check(receipt_path)[0]
        receipt=self.provider.commit(path,'full_training_state')
        tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK' if self.kind==REAL else 'SYNTHETIC_LOCAL_COPY_SHA256'
        if receipt['tier']!=tier or receipt['sha256']!=local['sha256'] or receipt['bytes']!=local['bytes']:
            raise ValueError('Provider full-byte readback not established')
        committed=dict(local,status='COMMITTED',object=path.name,provider=receipt)
        write(receipt_path,committed)
        return dict(committed,receipt_path=str(receipt_path))

    def check(self,receipt_path):
        receipt_path=Path(receipt_path).resolve();receipt_path.relative_to(self.root.resolve())
        r=read(receipt_path);p=receipt_path.parent/r['object']
        p.resolve().relative_to(self.root.resolve())
        tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK' if self.kind==REAL else 'SYNTHETIC_LOCAL_COPY_SHA256'
        if (r['status']!='COMMITTED' or r['identity']!=self.identity or r['execution_kind']!=self.kind
                or r['sha256']!=sha(p) or r['bytes']!=p.stat().st_size
                or r['provider']['tier']!=tier or r['provider']['sha256']!=r['sha256']
                or r['provider']['bytes']!=r['bytes']):raise ValueError('Committed checkpoint mismatch')
        return dict(r,receipt_path=str(receipt_path)),p

    def load(self,receipt_path):
        import torch
        _,path=self.check(receipt_path)
        return validate(torch.load(path,map_location='cpu',weights_only=False),self.identity,self.kind)


class Provider:
    execution_kind=REAL
    def __init__(self,storage):self.storage=storage
    def commit(self,path,role):return self.storage.commit(path,role)


def finish_pending_pause(failed_path,checkpoint_path,store,output):
    """Recover only a serialized safe boundary after persistence failure.

    The original owner must already be stopped. This creates a new immutable
    pause receipt; it does not alter the failed attempt or run any model calls.
    """
    failed=read(failed_path);local=read(Path(checkpoint_path).with_suffix('.LOCAL.json'))
    if (failed['status']!='PERSISTENCE_PENDING_NO_COMPUTE_RETRY'
            or failed['phase']!='SAVING_BOUNDARY' or failed['identity']!=store.identity
            or failed['execution_kind']!=store.kind or local['step']!=failed['step']):
        raise ValueError('Not a proven serialized boundary persistence failure')
    receipt=store.finish(checkpoint_path)
    state=store.load(receipt['receipt_path'])
    result=dict(status='PAUSED_DURABLE',step=state['step'],identity=store.identity,
                execution_kind=store.kind,checkpoint_receipt=receipt['receipt_path'],
                recovered_persistence_only=True,original_failure_sha256=sha(failed_path))
    write(output,result);return result
