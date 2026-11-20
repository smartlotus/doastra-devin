"""Linux ownership, deadline admission and immutable Drive generations."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
import uuid
from . import core as c
from .storage import CompactStore,atomic,sha

def read(p):return json.loads(Path(p).read_text('utf8'))

class ProjectLock:
    def __init__(self,root):self.root=Path(root)
    def __enter__(self):
        import fcntl
        self.root.mkdir(parents=True,exist_ok=True)
        self.stream=(self.root/'writer.lock').open('a')
        try:fcntl.flock(self.stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:self.stream.close();raise
        return self
    def __exit__(self,*args):self.stream.close()

def verify_inputs():
    for name,expected in read(c.ROOT/'SOURCE_MANIFEST.json').items():
        if name.startswith('runs/'):continue
        if sha(c.ROOT/name)!=expected:raise RuntimeError('Portable source changed: '+name)
    for item in read(c.ROOT/'INPUT_MANIFEST.json'):
        p=c.ROOT/item['path']
        if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise RuntimeError('Input changed: '+item['path'])
    import torch
    if not torch.cuda.is_bf16_supported(including_emulation=False):raise RuntimeError('Native BF16 unavailable')
    if 'L4' not in torch.cuda.get_device_name():raise RuntimeError('Unexpected GPU')

def cloud_admission(max_seconds=0):
    lease=read(c.ROOT/'LEASE.json');guard=read(c.ROOT/'COST_GUARD.json');now=time.time()
    if now>guard['valid_until'] or not guard['continue_work']:raise RuntimeError('Cost receipt stale or budget closing')
    if now+max_seconds>lease['stop_new_work_at']:raise TimeoutError('Original lease stop-new-work reached')

class CloudBudgetMixin:
    def tick(self,force=False,allow_stop=True):
        if not allow_stop:
            # Persistence is allowed inside the original closeout reserve even when
            # new computation has stopped. It never grants another update/control.
            lease=read(c.ROOT/'LEASE.json')
            if time.time()>lease['hard_deadline']-180:raise TimeoutError('Persistence reserve exhausted')
            now=time.monotonic();elapsed=now-self.last;self.last=now
            self.s['spent_s'][self.stage]=self.s['spent_s'].get(self.stage,0)+elapsed
            self.s.update(stage=self.stage,observed_unix=time.time())
            atomic(c.ROOT/'runs/cloud'/('BUDGET.json' if self.s.get('phase')!='qualification' else 'qualification/BUDGET.json'),self.s)
            return
        try:cloud_admission()
        except (RuntimeError,TimeoutError) as error:
            if self.s['pending'] is None and not self.defer_stop:raise self.pause_exception(str(error))
            raise
        return super().tick(force=force,allow_stop=allow_stop)
    def reserve(self,kind,limit,key):
        try:cloud_admission(300 if kind=='episode_resets' else 5)
        except (RuntimeError,TimeoutError) as error:
            if self.s['pending'] is None and not self.defer_stop:raise self.pause_exception(str(error))
            raise
        return super().reserve(kind,limit,key)

def commit_object(source,dest):
    source,dest=Path(source),Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    expected=sha(source);size=source.stat().st_size
    if dest.exists():
        if dest.stat().st_size!=size or sha(dest)!=expected:raise RuntimeError('Immutable cloud object collision')
    else:
        temp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.partial')
        with source.open('rb') as inp,temp.open('xb') as out:
            shutil.copyfileobj(inp,out,4*1024**2);out.flush();os.fsync(out.fileno())
        if temp.stat().st_size!=size or sha(temp)!=expected:raise RuntimeError('Cloud readback mismatch')
        os.replace(temp,dest)
    if sha(dest)!=expected:raise RuntimeError('Final Drive readback mismatch')
    return {'path':str(dest),'bytes':size,'sha256':expected,'level':'DRIVE_MOUNT_READBACK'}

class CloudStore(CompactStore):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.last_sync=time.time();self.context={}
        self.drive=Path(read(c.ROOT/'plans/cloud/CONTRACT.json')['cloud']['drive_root'])
    def payload(self,*args,**kwargs):
        value=super().payload(*args,**kwargs)
        processors=self.root.parent/'processors'
        context={'processor_files':{p.name:sha(p) for p in processors.iterdir() if p.is_file()},
          'processor_bytes':{p.name:p.read_bytes() for p in processors.iterdir() if p.is_file()},
          'train_only_stats':read(c.ROOT/'plans/20261018_smolvla_small_adaptation_pilot/TRAIN_ONLY_STATS.json'),
          'batch_plan':read(c.ROOT/'plans/cloud/BATCH_PLAN.json')}
        value['portable_context']={'metadata':self.context,'source_manifest':read(c.ROOT/'SOURCE_MANIFEST.json'),
           'input_manifest':read(c.ROOT/'INPUT_MANIFEST.json'),'environment':read(c.ROOT/'ENVIRONMENT.json'),'context':context}
        return value
    def restore(self,payload,*args,**kwargs):
        bound=payload['portable_context']
        for key,name in [('source_manifest','SOURCE_MANIFEST.json'),('input_manifest','INPUT_MANIFEST.json'),('environment','ENVIRONMENT.json')]:
            if bound[key]!=read(c.ROOT/name):raise ValueError('Portable identity drift: '+key)
        current=self.root.parent/'processors'
        actual={p.name:sha(p) for p in current.iterdir() if p.is_file()}
        if actual!=bound['context']['processor_files']:raise ValueError('Strict processor/config/stat archive mismatch')
        if any(hashlib.sha256(raw).hexdigest()!=actual[name] for name,raw in bound['context']['processor_bytes'].items()):raise ValueError('Archived processor bytes damaged')
        return super().restore(payload,*args,**kwargs)
    def save(self,payload,name):
        if (self.root/name).exists():raise FileExistsError('Completed cloud generation is immutable: '+name)
        if shutil.disk_usage(self.root).free<10*1024**3:raise OSError('8GiB floor plus2GiB archive reserve')
        receipt=super().save(payload,name)
        rel=self.root.relative_to(c.ROOT)
        objects=[commit_object(self.root/name,self.drive/rel/name),commit_object(self.root/Path(name).with_suffix('.json'),self.drive/rel/Path(name).with_suffix('.json'))]
        commit={'contract_digest':self.identity,'step':payload['step'],'objects':objects,'completed_epoch':time.time(),'level':'DRIVE_MOUNT_READBACK'}
        marker=self.drive/rel/(name+'.COMMITTED.json')
        if marker.exists():raise FileExistsError('Cloud commit marker already exists')
        atomic(marker,commit);self.last_sync=time.time()
        atomic(c.ROOT/'SYNC_STATUS.json',{'step':payload['step'],'last_sync_epoch':self.last_sync,'pending_generations':0,'receipt':commit})
        self.sync_evidence()
        return receipt
    def recovery(self,payload,generation):
        name=f'recovery_{generation:05d}_step_{payload["step"]:04d}.pt'
        receipt=self.save(payload,name);receipt['generation']=generation
        atomic(self.root/'LATEST.json',receipt);return receipt
    def sync_evidence(self):
        objects=[]
        for folder in (c.ROOT/'runs',c.ROOT/'reports'):
            for p in folder.rglob('*'):
                if not p.is_file() or p.suffix not in ('.json','.jsonl','.png','.npz','.npy','.safetensors'):continue
                # Mutable snapshots get unique content names; originals are never overwritten.
                relative=p.relative_to(c.ROOT);digest=sha(p)
                dest=self.drive/'evidence'/relative.parent/(p.stem+'_'+digest[:16]+p.suffix)
                objects.append({'original':relative.as_posix(),**commit_object(p,dest)})
        atomic(c.ROOT/'EVIDENCE_INDEX.json',{'objects':objects,'observed_epoch':time.time()})
        commit_object(c.ROOT/'EVIDENCE_INDEX.json',self.drive/'indexes'/('evidence_'+str(time.time_ns())+'.json'))

def record_weight_changes(model,base,step,run,frozen):
    import torch
    from .storage import frozen_manifest
    groups={}
    for name,param in model.named_parameters():
        if not param.requires_grad:continue
        category='expert' if '.lm_expert.' in name else name.split('.')[1]
        value=param.detach().cpu();initial=base[name]
        row=groups.setdefault(category,{'tensors':0,'changed_tensors':0,'changed_elements':0,'squared_delta':0.})
        count=int(torch.count_nonzero(value!=initial));delta=(value.float()-initial.float())
        row['tensors']+=1;row['changed_tensors']+=int(count>0);row['changed_elements']+=count;row['squared_delta']+=float(delta.square().sum())
    if any(x['changed_tensors']==0 for x in groups.values()):raise RuntimeError('A trainable group did not actually update')
    equal=frozen_manifest(model)==frozen
    if not equal:raise RuntimeError('Frozen VLM drift')
    atomic(Path(run)/f'WEIGHT_CHANGE_{step}.json',{'step':step,'groups':groups,'frozen_unchanged':equal})

class TraceJournal:
    """Flush each control locally; seal/sync immutable segments every30s/100rows."""
    def __init__(self,folder,key):
        self.folder=Path(folder)/'segments'/key;self.folder.mkdir(parents=True,exist_ok=False)
        self.drive=Path(read(c.ROOT/'plans/cloud/CONTRACT.json')['cloud']['drive_root'])
        self.sequence=0;self.count=0;self.last=time.monotonic();self.stream=None
        self.add({'kind':'EPISODE_OPENED','epoch':time.time(),'no_automatic_replay':True});self.seal()
    def add(self,row):
        if self.stream is None:
            self.path=self.folder/f'segment_{self.sequence:05d}.jsonl';self.stream=self.path.open('x',encoding='utf8')
        self.stream.write(json.dumps(row,allow_nan=False)+'\n');self.stream.flush();os.fsync(self.stream.fileno());self.count+=1
        if self.count>=100 or time.monotonic()-self.last>=30:self.seal()
    def seal(self):
        if self.stream is None:return
        self.stream.close();self.stream=None
        dest=self.drive/'inflight'/self.path.relative_to(c.ROOT)
        receipt=commit_object(self.path,dest)
        atomic(dest.with_name(dest.name+'.COMMITTED.json'),{'object':receipt,'rows':self.count,'epoch':time.time(),'sequence':self.sequence})
        self.sequence+=1;self.count=0;self.last=time.monotonic()
    def close(self):self.seal()
