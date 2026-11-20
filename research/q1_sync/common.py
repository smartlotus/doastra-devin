from pathlib import Path
import hashlib
import json
import os
import time
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='2'
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261019_q1_sync_implementation_v1'
RUN=ROOT/'runs/q1_sync_diagnostic_20261019_v1'
REPORT=ROOT/'reports/20261019_q1_sync_implementation_v1'
PHASES=('pre_render','top_scene','top_render','side_scene','side_render','truth')
JOINTS=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')
OFFSETS=np.array([(0,0),(1,0),(1,1),(0,1),(-1,0),(0,0)],dtype=np.float64)/1000

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_sha(x):
    a=np.ascontiguousarray(x)
    return hashlib.sha256(canonical(dict(dtype=a.dtype.str,shape=list(a.shape))).encode()+a.tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x,replace=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not replace:
        with p.open('x',encoding='utf8') as f:f.write(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    else:
        tmp=p.with_suffix(p.suffix+'.tmp')
        with tmp.open('w',encoding='utf8') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
def contained(base,name):
    p=(Path(base)/name).resolve()
    if Path(base).resolve() not in p.parents:raise ValueError('Evidence path escapes run')
    return p
def load_contract():
    c=read(PLAN/'CONTRACT.json')
    if digest({k:v for k,v in c.items() if k!='digest'})!=c['digest']:raise ValueError('Contract digest drift')
    for p,h in c['inputs_sha256'].items():
        if sha(p)!=h:raise ValueError('Frozen source drift: '+p)
    return c
def authorization(c):
    p=PLAN/'EXECUTION_AUTHORIZATION.json'
    if not p.is_file():raise PermissionError('Q1 requires current explicit scoped user authorization; no native call made')
    a=read(p)
    if a.get('contract_digest')!=c['digest'] or a.get('scope')!='Q1_ONLY' or a.get('authorized') is not True or not a.get('human_instruction_reference'):
        raise PermissionError('Authorization scope/contract/human reference mismatch')
    return a
def predicate(site_xy,body_xmat):
    d=float(np.linalg.norm(site_xy[0,:2]-site_xy[1,:2]))
    y=[np.arctan2(m.reshape(3,3)[1,0],m.reshape(3,3)[0,0]) for m in body_xmat]
    yaw=abs(float(np.degrees(np.arctan2(np.sin(y[0]-y[1]),np.cos(y[0]-y[1])))))
    return dict(distance_m=d,yaw_deg=yaw,success=bool(d<=.015 and yaw<=5))

class Budget:
    def __init__(self,run,c,clock=time.monotonic):
        self.run=Path(run);self.c=c;self.clock=clock;self.start=clock();self.used={k:0 for k in c['caps']['calls']};self.closed=False
    def tick(self):
        if self.clock()-self.start>=self.c['caps']['wall_s']:raise RuntimeError('Q1 wall cap; no retry')
    def charge(self,k,n=1):
        self.tick()
        if n<0 or k not in self.used or self.used[k]+n>self.c['caps']['calls'][k]:raise RuntimeError('Q1 call cap: '+k)
        self.used[k]+=n;self.persist('RUNNING')
    def persist(self,status):
        write(self.run/'BUDGET.json',dict(status=status,contract_digest=self.c['digest'],actual=self.used,wall_s=self.clock()-self.start,
            counter_semantics='Charged before call; INCOMPLETE counts are upper charges for attempts, not proof of completed native operations'),True)
