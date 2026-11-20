import shutil,time
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.angular_supervision.runtime import Budget,progress
from . import config,model

CACHE=config.REPORT/'cache'

def joint_view(z):
    # LeRobot concatenates state[5], top[64], side[64] per frame,
    # then flattens the two time steps. Joints are not a trailing block.
    if z.ndim!=2 or z.shape[1]!=266:raise ValueError('unexpected conditioning layout')
    return z.reshape(-1,2,133)[:,:,:5].reshape(-1,10)

def initialize_stage(run,seed):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    cfg=config.read(config.REFERENCE/'BRIDGE_CONFIG.json');cfg['seed']=seed
    cfg['config_digest']=bridge.bridge_config_digest(cfg)
    p=run/'BRIDGE_CONFIG.json'
    if p.exists() and config.read(p)!=cfg:raise ValueError('head configuration drift')
    common.write_json(p,cfg)
    for n in ('ACTION_STATS.json','FTE_SPLIT.json'):shutil.copy2(config.REFERENCE/n,run/n)
    manifest=config.read(CACHE/'FEATURES_MANIFEST.json')
    # Absolute paths point only to this task's immutable cached evidence.
    for v in manifest['episodes'].values():
        if v.get('file'):v['file']=str(CACHE/v['file'])
    common.write_json(run/'FEATURES_MANIFEST.json',manifest)

def cache(cfg,run):
    import torch
    torch.set_num_threads(4);CACHE.mkdir(parents=True,exist_ok=True);budget=Budget(run,1.)
    split=config.read(config.REFERENCE/'FTE_SPLIT.json');original=config.read(config.REFERENCE/'FEATURES_MANIFEST.json')
    path=CACHE/'FEATURES_MANIFEST.json'
    manifest=config.read(path) if path.exists() else {'episodes':{},'feature_dim':266,'extraction_seconds':0.}
    server=model.Conditioning(bridge.load_protocol());server.load();began=time.monotonic()
    try:
        for subset in ('train','validation'):
            for entry in split[subset]:
                eid=entry['episode_id'];ref=original['episodes'][eid]
                if not ref.get('file'):manifest['episodes'][eid]=ref;continue
                previous=manifest['episodes'].get(eid)
                if previous:
                    if common.sha256_file(CACHE/previous['file'])!=previous['sha256']:raise ValueError('cache drift')
                    continue
                source=config.REFERENCE/ref['file']
                if common.sha256_file(source)!=ref['sha256']:raise ValueError('original feature identity drift')
                arrays,_=bridge.load_episode_arrays(Path(config.read(config.REFERENCE/'BRIDGE_CONFIG.json')['source']['receipt']),entry)
                with np.load(source,allow_pickle=False) as old:
                    anchors=old['anchors'].copy();labels=old['labels'].copy();ids=old['episode_ids'].copy();steps=old['steps'].copy();joints=joint_view(old['z']).copy()
                zs=[]
                for anchor in anchors:
                    budget.tick();z=server.conditioning(bridge.window_observation(arrays,int(anchor)))
                    if z.shape!=(266,):raise ValueError('conditioning width differs')
                    zs.append(z);progress(run,'untrained encoder cache',windows_done=sum(v.get('windows',0) for v in manifest['episodes'].values())+len(zs),windows_planned=1168)
                z=np.stack(zs)
                if not np.array_equal(joint_view(z),joints):raise ValueError('proprioception changed')
                filename=ref['file'];common.atomic_npz(CACHE/filename,z=z,labels=labels,anchors=anchors,episode_ids=ids,steps=steps)
                manifest['episodes'][eid]=dict(ref,sha256=common.sha256_file(CACHE/filename));common.write_json(path,manifest)
        counts={s:sum(v.get('windows',0) for v in manifest['episodes'].values() if v['split']==s) for s in ('train','validation')}
        if counts!={'train':945,'validation':223}:raise ValueError('window counts differ')
        manifest.update(status='PASS',counts=counts,encoder_sha256=common.sha256_file(config.MODEL))
        return manifest
    finally:
        server.close();budget.account();manifest['extraction_seconds']+=time.monotonic()-began;common.write_json(path,manifest)
