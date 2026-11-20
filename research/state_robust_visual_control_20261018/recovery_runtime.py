"""One-owner budget, exact checkpoints and shared P2 observation boundary."""
from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import time
import uuid

import numpy as np
import torch

from research import short01_act_model_20261017 as act
from research import short01_act_data_20261017 as source_adapter
from .masking import condition_inputs

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/20261018_state_robust_visual_control/recovery_v3'
RUN = ROOT / 'runs/state_robust_p2_recovery_v3_20261018'
REPORT = ROOT / 'reports/state_robust_visual_control_20261018'


class Pause(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''): h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('x', encoding='utf8') as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    for attempt in range(6):
        try:
            os.replace(temp, path); return
        except PermissionError:
            if attempt == 5: raise
            time.sleep(.02 * 2**attempt)


def fingerprint(value):
    """Include dtype and shape; never hash truncated ndarray representations."""
    h = hashlib.sha256()
    def add(v):
        h.update(type(v).__name__.encode())
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=lambda x: (type(x).__name__, str(x))): add(k); add(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(str(len(v)).encode())
            for item in v: add(item)
        else: h.update(repr(v).encode())
    add(value); return h.hexdigest()


def load_contract(verify=True):
    c = read(PLAN / 'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:
        raise ValueError('Recovery contract digest drift')
    resolved=dict(c['source_hashes'])
    revision=PLAN/'RUNTIME_REVISION_001.json'
    if revision.exists():
        v=read(revision)
        if v['base_digest']!=c['digest']:raise ValueError('Runtime revision base differs')
        if not set(v['replacements']).issubset(resolved):raise ValueError('Runtime revision escapes frozen source scope')
        for p,item in v['replacements'].items():
            if item['previous_sha256']!=resolved[p]:raise ValueError('Runtime revision old identity differs')
            resolved[p]=item['sha256']
        c['_runtime_revision_sha256']=sha(revision)
    if verify:
        for p, h in resolved.items():
            if sha(p)!=h: raise ValueError('Frozen source/input identity drift: '+p)
    return c


def validate_entry(state,resume):
    expected='PAUSED' if resume else 'PREPARED'
    if state['status']!=expected or state['pending'] or state['session_open']:
        raise RuntimeError('Exact clean '+expected+' required; no duplicate or UNKNOWN replay')


def observation(obs, stats, arm):
    names = ('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')
    prepared_stats=dict(stats,images=dict(mean=[.485,.456,.406],std=[.229,.224,.225]))
    values = source_adapter.observation_numpy({k:obs[k] for k in ('cam_top','cam_side')},
                   np.asarray([obs[n] for n in names], np.float32), prepared_stats)
    return condition_inputs(values, arm)


class Server:
    def __init__(self, policy, stats, arm, device='cuda', guard=lambda:None):
        self.policy=policy; self.stats=stats; self.arm=arm; self.device=device; self.guard=guard
        self.chunks=[]; self.inputs=[]
    def synchronize(self):
        if self.device=='cuda': torch.cuda.synchronize()
    def chunk(self, window):
        self.guard()
        values=observation(window[-1], self.stats, self.arm)
        self.inputs.append({k:sha_array(v) for k,v in values.items()})
        batch={k:torch.from_numpy(v[None]).to(self.device) for k,v in values.items()}
        self.policy.eval()
        with torch.inference_mode(): pred=self.policy.predict_action_chunk(batch)
        if tuple(pred.shape)!=(1,16,2): raise ValueError('ACT must predict16 XY vectors')
        value=source_adapter.unnormalize(pred[0,:6].detach().cpu().numpy(),self.stats['action']).astype(np.float32)
        if not np.isfinite(value).all() or np.abs(value).max()>1: raise ValueError('Invalid physical action')
        self.chunks.append(value.copy()); return value


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sampler(lengths, seed, arm):
    if arm not in ('FULL','MASK'): raise ValueError('Unregistered arm')
    return act.Sampler(lengths, seed)  # arm never alters sampling or CVAE random stream


class Budget:
    def __init__(self, c, run=RUN):
        self.c=c; self.run=Path(run); self.path=self.run/'BUDGET.json'; self.anchor=time.monotonic()
        self.stage='preparation'; self.last_save=0.
        self.s=read(self.path) if self.path.exists() else dict(
            contract_digest=c['digest'],status='PREPARED',spent_s=dict(c['inherited']['spent_s']),
            actual=dict(c['inherited']['actual']),completed={},pending=None,session_open=None,
            runtime_revision_sha256=c.get('_runtime_revision_sha256'))
        if self.s['contract_digest']!=c['digest']: raise ValueError('Budget identity differs')
        if self.s.get('runtime_revision_sha256')!=c.get('_runtime_revision_sha256'):raise ValueError('Runtime revision differs from admitted budget')
    def persist(self):
        atomic(self.path,self.s); self.last_save=time.monotonic()
    def tick(self, force=False):
        now=time.monotonic();self.s['spent_s'][self.stage]+=max(0,now-self.anchor);self.anchor=now
        if force or now-self.last_save>5:self.persist()
        if sum(self.s['spent_s'].values())>=self.c['caps']['total_s']: raise RuntimeError('Aggregate activity cap')
        if self.s['spent_s'][self.stage]>=self.c['caps']['stage_s'][self.stage]: raise RuntimeError('Stage activity cap')
        for k,v in self.c['caps']['actual'].items():
            if self.s['actual'].get(k,0)>v: raise RuntimeError('Counter cap: '+k)
    def enter(self, stage):
        self.tick(True);self.stage=stage;self.anchor=time.monotonic();self.persist()
    def reserve(self,key,counts):
        if self.s['pending'] is not None:raise RuntimeError('Unresolved previous unit; preserve UNKNOWN')
        for k,v in counts.items():
            if self.s['actual'].get(k,0)+v>self.c['caps']['actual'][k]:raise RuntimeError('No remaining budget: '+k)
        for k,v in counts.items():self.s['actual'][k]=self.s['actual'].get(k,0)+v
        self.s['pending']={'key':key,'counts':counts};self.tick(True)
    def commit(self):
        self.s['pending']=None;self.tick(True)
    def storage(self, temporary=None):
        roots=[self.run,*(ROOT/p for p in self.c['inherited']['retained_roots'])]
        used=sum(p.stat().st_size for d in roots for p in d.rglob('*') if p.is_file())
        temp=self.c['caps']['checkpoint_temp_bytes'] if temporary is None else temporary
        if used+temp>self.c['caps']['output_bytes'] or shutil.disk_usage(ROOT).free<self.c['caps']['free_floor_bytes']+temp:
            raise RuntimeError('Exact storage output/free-floor admission failed')
        return used
    def stopping(self):
        self.tick()
        return (ROOT/'STOP').exists() or (self.run/'STOP').exists()


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda']])


def payload(step, policy, opt, sched, stream, key, digest):
    return dict(step=step,model=policy.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                sampler=stream.state(),rng=rng(),key=key,contract_digest=digest)


def save_checkpoint(path, state):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    decoded=torch.load(temp,map_location='cpu',weights_only=False)
    f=fingerprint(state)
    if f!=fingerprint(decoded):raise ValueError('Checkpoint readback differs')
    os.replace(temp,path);record=dict(step=state['step'],sha256=sha(path),state_identity=f,
                                      contract_digest=state['contract_digest'],bytes=path.stat().st_size)
    atomic(path.with_suffix('.json'),record);return record


def restore(path, policy, opt, sched, stream, expected_sha, expected_step):
    if sha(path)!=expected_sha:raise ValueError('Recovery checkpoint hash differs')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['step']!=expected_step:raise ValueError('Recovery checkpoint cursor differs')
    policy.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler']);stream.restore(state['sampler']);restore_rng(state['rng'])
    for k,v in [('model',policy.state_dict()),('optimizer',opt.state_dict()),('scheduler',sched.state_dict()),
                ('sampler',stream.state()),('rng',rng())]:
        if fingerprint(v)!=fingerprint(state[k]):raise ValueError('Restored field differs: '+k)
    return state
