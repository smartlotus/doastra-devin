"""Pure NumPy real-episode reader and fixed optimizer-batch sampler. No Torch import."""
from pathlib import Path
import hashlib,json
import numpy as np
from extensions.can_r2.act_adapter import format_batch,CAMERAS,JOINT_NAMES,CanACTSpec

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def batch_digest(batch):
    h=hashlib.sha256()
    for key in sorted(batch):
        a=np.ascontiguousarray(batch[key]);h.update(key.encode());h.update(a.dtype.str.encode());h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()
class Dataset:
    def __init__(self,root):
        self.root=Path(root).resolve();self.unit=read(self.root/'WORK_UNIT.json')
        if self.unit['contract_id']!=digest({k:v for k,v in self.unit.items() if k!='contract_id'}) or self.unit['schema']!='doastra.can.act_min.work_unit.v1':raise ValueError('Exact Can unit identity required')
        for item in self.unit['assets']:
            p=self.path(item['path'])
            if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('Changed actual production member:'+item['path'])
        self.data=read(self.root/'DATA_MANIFEST.json');self.stats=read(self.root/'STATS.json')
        if self.data['schema']!='doastra.can.one_engineering_episode.input.v1' or self.data['episode_admitted']!=1 or self.data['formal_PH_conversion_qualified_episodes']!=0 or self.data['independent_new_sources']!=0:raise ValueError('Exactly one admitted current-stack engineering episode required')
        if self.data['fit_ids']!=self.stats['fit_ids'] or self.stats['fit_observation_indices']!=list(range(118)) or self.stats['fit_action_indices']!=list(range(118)):raise ValueError('Same-source trainonly118fit indices required')
        self.q=np.load(self.path('data/proprioception.npy'),allow_pickle=False);self.a=np.load(self.path('data/applied_actions.npy'),allow_pickle=False)
        if self.q.shape!=(119,9) or self.a.shape!=(118,7) or self.q.dtype!=np.float64 or self.a.dtype!=np.float64 or not np.isfinite(self.q).all() or not np.isfinite(self.a).all() or np.abs(self.a).max()>1:raise ValueError('119x9 observations/118x7 untouched actions required')
        if hashlib.sha256(self.a.tobytes()).hexdigest()!=self.data['action_array_sha256']:raise ValueError('Original expert action identity differs')
        if self.data['joint_names']!=list(JOINT_NAMES) or self.data['cameras']!=list(CAMERAS):raise ValueError('Can-only feature schema differs')
        if self.unit['recipe']['batch_size']!=1 or self.unit['recipe']['frame_order']!=[0,58,117] or self.unit['recipe']['chunk_size']!=16:raise ValueError('Fixed engineering batch contract differs')
    def path(self,name):
        raw=self.root/name
        if Path(name).is_absolute() or '..' in Path(name).parts or raw.is_symlink():raise ValueError('Relative non-symlink member required')
        p=raw.resolve();p.relative_to(self.root)
        if not p.is_file():raise ValueError('Actual relative regular file required')
        return p
    def batch(self,frame):
        if type(frame) is not int or not 0<=frame<118:raise ValueError('Only actually paired training positions0..117')
        images={camera:np.load(self.path('data/frames/observation_'+str(frame).zfill(3)+'_'+camera+'.npy'),allow_pickle=False)[None] for camera in CAMERAS}
        chunks=np.zeros((1,16,7),dtype=np.float64);mask=np.ones((1,16),dtype=np.bool_);n=min(16,118-frame);chunks[0,:n]=self.a[frame:frame+n];mask[0,:n]=False
        out=format_batch(self.q[frame:frame+1],chunks,images,mask,self.stats,fit_ids=self.data['fit_ids'],joint_names=JOINT_NAMES,spec=CanACTSpec())
        if out['action_is_pad'].sum()!=16-n:raise ValueError('Tail padding mask differs')
        return out
class Sampler:
    def __init__(self,dataset):self.order=list(dataset.unit['recipe']['frame_order']);self.cursor=0;self.trace=[];self.identity=dataset.unit['contract_id']
    def draw(self):
        if self.cursor>=len(self.order):raise ValueError('Finite3main batches exhausted; no extra epoch')
        value=self.order[self.cursor];self.trace.append(value);self.cursor+=1;return value
    def state(self):return dict(order=self.order.copy(),cursor=self.cursor,trace=self.trace.copy(),contract_id=self.identity,episode_exposure=self.cursor)
    def restore(self,value):
        if value['order']!=self.order or value['contract_id']!=self.identity or type(value['cursor']) is not int or not 0<=value['cursor']<=3 or value['trace']!=self.order[:value['cursor']] or value['episode_exposure']!=value['cursor']:raise ValueError('Sampler order/cursor/exposure differs')
        self.cursor=value['cursor'];self.trace=value['trace'].copy()
