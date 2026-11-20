"""Finite feature/readout cost rehearsal, never a scientific training endpoint."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
PLAN=ROOT/'plans/20261017_readout_pilot_preparation'
OUT=ROOT/'reports/readout_pilot_preparation_20261017'
ART=ROOT/'data/standalone_fte_20261017'
RUN=ROOT/'runs/fte_bridge_20261007'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p)
    if not p.resolve().is_relative_to(ROOT):raise ValueError('output outside project')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def prepare():
    from research.skill_recovery import teacher_feature_bridge as b
    split=read(RUN/'FTE_SPLIT.json');windows=[]
    receipt=read(RUN/'BRIDGE_CONFIG.json')['source']['receipt']
    for e in sorted(split['train'],key=lambda e:e['episode_id']):
        for anchor in range(0,e['steps']-6+1,6):
            windows.append(dict(episode_id=e['episode_id'],anchor=anchor,folder=str(b.material_folder(receipt,e['episode_id']))))
    windows=windows[:32]
    if len(windows)!=32:raise ValueError('not enough fixed training windows')
    pool=ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json'
    dev=sorted(read(pool)['resets'],key=lambda e:e['seed'])[:20]
    sources=[Path(__file__),ROOT/'scripts/run.ps1',RUN/'FTE_SPLIT.json',RUN/'FEATURES_MANIFEST.json',pool]
    sources+=list(ART.glob('*.json'))+list(ART.glob('*.safetensors'))
    for folder in sorted({w['folder'] for w in windows}):
        sources += [Path(folder)/(n+'.npy') for n in ('cam_top','cam_side','joint_state','action_xy')]
    write(PLAN/'METER_CONTRACT.json',dict(schema='readout-package-meter-v1',
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra2026-10-17 bounded metering package',
        scope='CPU/GPU readout cost rehearsal only; checkpoints cannot become scientific endpoints',
        windows=windows,max_windows=32,backbones=['task','random42001'],readouts=['GAP','spatial'],
        replicate=6101,readout_seed=106101,head_seed=6101,batch_seed=806101,
        updates_per_cell=32,max_updates_total=128,batch_size=64,lr=3e-4,weight_decay=0.,
        loss='SmoothL1 beta0.02',gradient_clip=10.,dtype='float32',
        scale='per-image64D LayerNorm affine=false eps1e-5',spatial_temperature=1.,
        max_wall_s=300,max_output_bytes=256*1024**2,min_free_bytes=1024**3,
        new_physics=0,new_render=0,new_teacher_actions=0,new_roots=0,
        formal_pilot_executed=False,formal_initialization='must restart from paired initialization; meter weights discarded',
        proposed_formal_replicates=[6101,6102],proposed_formal_updates_per_cell=3000,
        development_states=dev,development_pool_note='opened P1, sorted first20IDs, no outcome-based selection; not confirmation',
        inputs={str(p.resolve()):sha(p) for p in set(sources)}))
    print('Prepared finite metering contract and20development IDs')

def run():
    c=read(PLAN/'METER_CONTRACT.json')
    for name,h in c['inputs'].items():
        if sha(name)!=h:raise ValueError('input drift: '+name)
    if (OUT/'METER_RESULT.json').exists() or (OUT/'METER_FAILURE.json').exists():raise FileExistsError('retain existing rehearsal outcome')
    import numpy as np
    import torch
    import shutil
    from torch import nn
    from safetensors.torch import load_file
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame
    from research.skill_recovery import teacher_feature_bridge as b
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();cache={};rows=[];updates=0;feature_calls=0
    def guard():
        if time.monotonic()-started>c['max_wall_s']:raise TimeoutError('300s finite metering cap')
        if (ROOT/'STOP').exists() or (PLAN/'STOP').exists():raise RuntimeError('STOP requested')
        if shutil.disk_usage(ROOT).free<c['min_free_bytes']:raise RuntimeError('free space guard')
        if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['max_output_bytes']:raise RuntimeError('256MiB output guard')
    def tensor_hash(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    try:
        guard()
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.cuda.init();torch.cuda.reset_peak_memory_stats()
        cfg=PreTrainedConfig.from_pretrained(str(ART));cfg.device='cuda'
        features=read(ART/'features.json');pre,_=make_pre_post_processors(cfg,pretrained_path=str(ART))
        weights=load_file(str(ART/'encoder.safetensors'))
        names=cfg.image_features.keys();maps_shape=None
        for origin in c['backbones']:
            guard();t=time.perf_counter()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42001);encoder=DiffusionRgbEncoder(cfg)
            if origin=='task':encoder.backbone.load_state_dict({k[len('backbone.'):]:v for k,v in weights.items() if k.startswith('backbone.')},strict=True)
            backbone=encoder.backbone.eval().to('cuda')
            for p in backbone.parameters():p.requires_grad_(False)
            initial_hash=tensor_hash(backbone.state_dict());torch.cuda.synchronize();load_s=time.perf_counter()-t
            maps=[];joints=[];labels=[];t=time.perf_counter()
            for w in c['windows']:
                guard();folder=Path(w['folder']);a={n:np.load(folder/(n+'.npy'),mmap_mode='r') for n in ('cam_top','cam_side','joint_state','action_xy')}
                window=b.window_observation(a,w['anchor']);ims=[];states=[]
                with torch.inference_mode():
                    for frame in window:
                        raw=build_inference_frame(observation=frame,ds_features=features,device=torch.device('cuda'));v=pre(raw)
                        ims.append(torch.stack([v[k] for k in names],dim=1));states.append(v['observation.state'])
                    images=torch.stack(ims,dim=1).flatten(0,2)
                    fmap=backbone(images).detach().cpu().numpy()
                maps.append(fmap);joints.append(torch.stack(states,dim=1)[0].cpu().numpy());labels.append(np.asarray(a['action_xy'][w['anchor']:w['anchor']+6]))
                feature_calls+=1
            torch.cuda.synchronize();extract_s=time.perf_counter()-t
            if tensor_hash(backbone.state_dict())!=initial_hash:raise ValueError('frozen backbone changed')
            maps=np.stack(maps).astype(np.float32);joints=np.stack(joints).astype(np.float32);labels=np.stack(labels).astype(np.float32)
            if maps.shape!=(32,4,512,7,7):raise ValueError('unexpected feature-map interface')
            maps_shape=maps.shape
            path=OUT/f'{origin}_frozen_maps.npz';np.savez_compressed(path,maps=maps,joints=joints,labels=labels)
            cache[origin]=dict(path=path.name,sha256=sha(path),bytes=path.stat().st_size,load_s=load_s,extract_s=extract_s,
                               backbone_tensor_sha256=initial_hash,parameters=sum(p.numel() for p in backbone.parameters()))
            del backbone,encoder
            torch.cuda.empty_cache();guard()
        batch_rng=np.random.default_rng(c['batch_seed'])
        # One shuffled stream shared by all four cells; enough epochs to fill64contexts/update.
        order=[]
        while len(order)<c['updates_per_cell']*c['batch_size']:order.extend(batch_rng.permutation(32).tolist())
        batches=np.array(order[:c['updates_per_cell']*c['batch_size']],dtype=np.int64).reshape(32,64)
        np.save(OUT/'FIXED_BATCH_PLAN.npy',batches,allow_pickle=False)
        reference_initial={};stats=b.ActionStats(read(ART/'action_stats_6101.json'))
        for origin in c['backbones']:
            with np.load(OUT/cache[origin]['path']) as z:
                fmap=torch.from_numpy(z['maps']).to('cuda');state=torch.from_numpy(z['joints']).to('cuda');target=torch.from_numpy(stats.normalize(z['labels'])).to('cuda')
            for kind in c['readouts']:
                guard()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(c['readout_seed'])
                    readout=(nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,64),nn.ReLU()) if kind=='GAP' else
                             nn.Sequential(type(encoder_pool())((512,7,7),num_kp=32),nn.Flatten(),nn.Linear(64,64),nn.ReLU()))
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(c['head_seed']);head=b.build_head(266,read(ART/'head_config_6101.json'))
                rh=tensor_hash(readout.state_dict());hh=tensor_hash(head.state_dict())
                if kind in reference_initial and reference_initial[kind]!=rh:raise ValueError('unpaired readout initialization')
                reference_initial[kind]=rh
                readout.to('cuda');head.to('cuda');normal=nn.LayerNorm(64,elementwise_affine=False,eps=1e-5).to('cuda')
                opt=torch.optim.AdamW([*readout.parameters(),*head.parameters()],lr=c['lr'],weight_decay=0.)
                parameters=[*readout.parameters(),*head.parameters()];before=None;after=None;entropy=None
                torch.cuda.synchronize();t=time.perf_counter()
                for indices in batches:
                    guard();x=fmap[indices].reshape(-1,512,7,7)
                    raw=readout(x);normalized=normal(raw)
                    if before is None:
                        before=dict(mean=float(raw.detach().mean()),variance=float(raw.detach().var(unbiased=False)))
                        after=dict(mean=float(normalized.detach().mean()),variance=float(normalized.detach().var(unbiased=False)))
                        if kind=='spatial':
                            distribution=readout[0].nets(x).flatten(2).softmax(-1).detach()
                            entropy=float((-(distribution*distribution.clamp_min(1e-30).log()).sum(-1)).mean())
                    z=torch.cat([state[indices],normalized.reshape(64,2,128)],dim=-1).flatten(1)
                    prediction=head(z);loss=torch.nn.functional.smooth_l1_loss(prediction,target[indices],beta=.02)
                    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,10.);opt.step();updates+=1
                torch.cuda.synchronize();update_s=time.perf_counter()-t
                rows.append(dict(origin=origin,readout=kind,updates=32,update_s=update_s,readout_init_sha256=rh,head_init_sha256=hh,
                    before_scale=before,after_scale=after,spatial_entropy=entropy,
                    trainable_parameters=sum(p.numel() for p in parameters),last_loss=float(loss.detach()),
                    checkpoint_saved=False,scientific_endpoint=False))
                del opt,parameters,readout,head
                torch.cuda.empty_cache();guard()
            del fmap,state,target
            torch.cuda.empty_cache()
        if len({r['head_init_sha256'] for r in rows})!=1:raise ValueError('head initialization not paired')
        guard()
        write(OUT/'METER_RESULT.json',dict(status='COMPLETE_METER_ONLY',formal_training_started=False,
            activity_s=time.monotonic()-started,feature_calls=feature_calls,optimizer_updates=updates,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            cache=cache,cells=rows,batch_plan_sha256=sha(OUT/'FIXED_BATCH_PLAN.npy'),
            logical_output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
            max_wall_s=c['max_wall_s'],max_output_bytes=c['max_output_bytes'],
            no_resume_into_formal_endpoint=True,new_physics=0,new_render=0,new_teacher_actions=0,new_roots=0))
        print(read(OUT/'METER_RESULT.json'))
    except BaseException as e:
        write(OUT/'METER_FAILURE.json',dict(status='STOPPED_METER',error_type=type(e).__name__,error=str(e),
             activity_s=time.monotonic()-started,completed_updates=updates,feature_calls=feature_calls,formal_training_started=False))
        raise

def encoder_pool():
    from lerobot.policies.diffusion.modeling_diffusion import SpatialSoftmax
    # Return a class instance only to expose its class without constructing a neural encoder.
    return SpatialSoftmax((512,7,7),num_kp=32)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);a=p.parse_args()
    prepare() if a.command=='prepare' else run()
