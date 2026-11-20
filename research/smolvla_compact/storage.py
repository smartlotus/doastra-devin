"""Frozen-base references plus all trainable tensors and complete optimizer state."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def rng_state():
    import numpy as np
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def trainable_state(model):
    return {k:p.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad}


def tensor_digest(tensor):
    import torch
    return hashlib.sha256(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def frozen_manifest(model):
    return {k:tensor_digest(p) for k,p in model.named_parameters() if not p.requires_grad}


def apply_trainable(model,state):
    import torch
    params=dict(model.named_parameters())
    expected={k for k,p in params.items() if p.requires_grad}
    if set(state)!=expected:raise ValueError('Trainable tensor names differ')
    with torch.no_grad():
        for k,value in state.items():
            if value.shape!=params[k].shape or value.dtype!=params[k].dtype:raise ValueError('Trainable shape/dtype drift: '+k)
            params[k].copy_(value.to(params[k].device))


class ExactSampler:
    """A pre-frozen batch permutation and next-unconsumed cursor."""
    def __init__(self,indices,cursor=0):
        self.indices=list(map(int,indices));self.cursor=int(cursor)
        if not 0<=self.cursor<=len(self.indices):raise ValueError('Sampler cursor')

    def peek(self):
        if self.cursor>=len(self.indices):raise StopIteration
        return self.indices[self.cursor]

    def commit(self):self.cursor+=1

    def state_dict(self):return {'indices':self.indices,'cursor':self.cursor}

    def load_state_dict(self,state):
        if list(state['indices'])!=self.indices:raise ValueError('Different sampler plan')
        if not 0<=state['cursor']<=len(self.indices):raise ValueError('Sampler cursor')
        self.cursor=state['cursor']


class CompactStore:
    def __init__(self,root,identity,base_binding,frozen):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.identity=identity;self.base_binding=base_binding;self.frozen=frozen

    def payload(self,model,optimizer,scheduler,sampler,step,budget):
        names={id(p):k for k,p in model.named_parameters()}
        return {'schema':1,'contract_digest':self.identity,'base_binding':self.base_binding,
                'frozen_manifest':self.frozen,'trainable':trainable_state(model),
                'trainable_parameter_order':[{'name':k,'shape':list(p.shape),'dtype':str(p.dtype)} for k,p in model.named_parameters() if p.requires_grad],
                'optimizer_parameter_groups':[[names[id(p)] for p in group['params']] for group in optimizer.param_groups] if optimizer else None,
                'optimizer':optimizer.state_dict() if optimizer else None,
                'scheduler':scheduler.state_dict() if scheduler else None,
                'sampler':sampler.state_dict(),'rng':rng_state(),'step':step,'budget':budget}

    def save(self,payload,name):
        import torch
        if Path(name).name!=name or not name.endswith('.pt'):raise ValueError('Checkpoint basename')
        final=self.root/name
        temp=final.with_name(name+'.'+uuid.uuid4().hex+'.tmp')
        # Never touch an older generation until the temporary archive exists,
        # parses and its contract and tensor inventory pass validation.
        torch.save(payload,temp)
        probe=torch.load(temp,map_location='cpu',weights_only=False,mmap=True)
        if probe['contract_digest']!=self.identity or probe['base_binding']!=self.base_binding or set(probe['trainable'])!=set(payload['trainable']):
            raise ValueError('Temporary checkpoint validation failed')
        del probe
        digest=sha(temp);size=temp.stat().st_size
        os.replace(temp,final)
        receipt={'file':name,'sha256':digest,'bytes':size,'step':payload['step'],
                 'contract_digest':self.identity,'kind':'trainable_delta+complete_optimizer_RNG_sampler' if payload['optimizer'] else 'trainable_delta_only'}
        atomic(final.with_suffix('.json'),receipt)
        return receipt

    def recovery(self,payload,generation):
        name='recovery_'+str(generation%2)+'.pt'
        receipt=self.save(payload,name)
        receipt['generation']=generation
        atomic(self.root/'LATEST.json',receipt)
        return receipt

    def load(self,receipt):
        import torch
        path=self.root/receipt['file']
        if path.parent!=self.root or sha(path)!=receipt['sha256']:raise ValueError('Checkpoint checksum mismatch')
        payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if payload['contract_digest']!=self.identity or payload['base_binding']!=self.base_binding or payload['frozen_manifest']!=self.frozen:
            raise ValueError('Checkpoint contract/Base/frozen identity drift')
        return payload

    def restore(self,payload,model,optimizer,scheduler,sampler):
        if frozen_manifest(model)!=self.frozen:raise ValueError('Reconstructed frozen Base differs')
        actual=[{'name':k,'shape':list(p.shape),'dtype':str(p.dtype)} for k,p in model.named_parameters() if p.requires_grad]
        if actual!=payload['trainable_parameter_order']:raise ValueError('Optimizer parameter names/order/shape/dtype differ')
        apply_trainable(model,payload['trainable'])
        if optimizer:
            if payload['optimizer'] is None:raise ValueError('Not a recovery checkpoint')
            names={id(p):k for k,p in model.named_parameters()}
            groups=[[names[id(p)] for p in group['params']] for group in optimizer.param_groups]
            if groups!=payload['optimizer_parameter_groups']:raise ValueError('Optimizer positional parameter mapping differs')
            optimizer.load_state_dict(payload['optimizer'])
            scheduler.load_state_dict(payload['scheduler'])
        sampler.load_state_dict(payload['sampler']);restore_rng(payload['rng'])
        return payload['step'],payload['budget']
