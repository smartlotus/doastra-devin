from pathlib import Path
import numpy as np
from research.p1_closeout.data import Windows as OriginalWindows
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.angular_supervision.runtime import Budget,progress
from . import config,model


def cache(cfg,run):
    import torch
    torch.set_num_threads(4);run=Path(run);path=config.REPORT/'FEATURES.npz'
    if path.exists():
        p=config.read(config.REPORT/'CACHE_MANIFEST.json')
        if common.sha256_file(path)!=p['sha256'] or p['backbone_sha256']!=common.sha256_file(config.MODEL):raise ValueError('R3M cache drift')
        return p
    data=OriginalWindows(cfg);encoder=model.build(cfg);encoder.eval();budget=Budget(run,1.)
    arrays={};counts={}
    try:
        with torch.inference_mode():
            for split in ('train','validation'):
                blocks=[];labels=[]
                for start in range(0,len(data.pools[split]),8):
                    budget.tick();indices=range(start,min(start+8,len(data.pools[split])))
                    x,y=data.batch(indices,split=split,device='cuda')
                    blocks.append(encoder.encode(x).cpu().numpy());labels.append(y.cpu().numpy())
                    progress(run,'cache frozen R3M',split=split,windows_done=start+len(blocks[-1]),windows_planned=len(data.pools[split]))
                arrays[split+'_z']=np.concatenate(blocks);arrays[split+'_y']=np.concatenate(labels);counts[split]=len(data.pools[split])
        if counts!={'train':945,'validation':223}:raise ValueError('R3M legal window counts differ')
        arrays.update(state_min=data.state_min,state_span=data.state_span)
        common.atomic_npz(path,**arrays)
        manifest={'status':'PASS','sha256':common.sha256_file(path),'counts':counts,'backbone_sha256':common.sha256_file(config.MODEL),
            'preprocessing':'exact original frozen BC224x224 ImageNet mean/std; matches official R3M224 path',
            'feature_dim':2058,'raw_preparation_elapsed_s':budget.state['spent_seconds'],'teacher_queries':0}
        common.write_json(config.REPORT/'CACHE_MANIFEST.json',manifest);return manifest
    finally:encoder.cpu();del encoder;torch.cuda.empty_cache();budget.account()


class CachedWindows:
    def __init__(self,cfg):
        # Keep the small feature arrays in RAM; indexing an NpzFile would
        # decompress the entire member again for every eight-window microbatch.
        with np.load(config.REPORT/'FEATURES.npz',allow_pickle=False) as material:
            self.a={k:material[k].copy() for k in material.files}
        self.pools={s:list(range(len(self.a[s+'_z']))) for s in ('train','validation')}
        self.state_min=self.a['state_min'];self.state_span=self.a['state_span']
        self.stats=bridge.ActionStats(config.read(config.ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
    def batch(self,indices,split='train',device='cuda'):
        import torch
        i=np.asarray(list(indices),dtype=np.int64)
        return {'cached_z':torch.from_numpy(self.a[split+'_z'][i]).to(device)},torch.from_numpy(self.a[split+'_y'][i]).to(device)
