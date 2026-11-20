"""Bounded numerical identity audit and serving asset repair. No simulation."""
from pathlib import Path
import hashlib
import json
import sys
import importlib.metadata
import time
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
ART=ROOT/'data/standalone_fte_20261017'
OLD=ROOT/'runs/readout_formal_pilot_20261017'
OUT=ROOT/'reports/readout_recovery_audit_20261017'
ASSETS=OUT/'verified_backbones'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def tensor_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

class VerifiedServer:
    def __init__(self,origin,kind,seed,manifest,device='cuda'):
        import torch
        from safetensors.torch import load_file
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.utils import build_inference_frame
        from research.skill_recovery import teacher_feature_bridge as bridge
        from research.readout_full_cost_20261017 import make_readout
        self.torch=torch;self.device=device;self.build_frame=build_inference_frame
        self.cfg=PreTrainedConfig.from_pretrained(str(ART));self.cfg.device=device
        self.pre,_=make_pre_post_processors(self.cfg,pretrained_path=str(ART))
        self.features=read(ART/'features.json');self.camera_order=list(self.cfg.image_features)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42001);encoder=DiffusionRgbEncoder(self.cfg)
        record=manifest['backbones'][origin];asset=ROOT/record['path']
        if sha(asset)!=record['file_sha256']:raise ValueError('backbone file identity')
        encoder.backbone.load_state_dict(load_file(str(asset)),strict=True)
        if tensor_hash(encoder.backbone.state_dict())!=record['tensor_sha256']:raise ValueError('backbone tensor identity')
        self.backbone=encoder.backbone.to(device).eval()
        for p in self.backbone.parameters():p.requires_grad_(False)
        folder=OLD/'models'/f'{origin}_{kind}_seed{seed}';ptr=read(folder/'CHECKPOINT.json')
        file=folder/ptr['current']
        if sha(file)!=ptr['current_sha256']:raise ValueError('endpoint file identity')
        payload=torch.load(file,map_location='cpu',weights_only=False)
        if payload['update']!=3000 or payload['contract_sha256']!=sha(OLD/'CONTRACT_FROZEN.json'):raise ValueError('endpoint contract identity')
        self.readout=make_readout(kind);self.head=bridge.build_head(266,read(ART/'head_config_6101.json'))
        self.readout.load_state_dict(payload['readout']);self.head.load_state_dict(payload['head'])
        self.readout.to(device).eval();self.head.to(device).eval()
        self.normal=torch.nn.LayerNorm(64,elementwise_affine=False,eps=1e-5).to(device).eval()
        self.stats=bridge.ActionStats(read(ART/'action_stats_6101.json'))
        self.identity=dict(backbone_tensor_sha256=tensor_hash(self.backbone.state_dict()),readout_tensor_sha256=tensor_hash(self.readout.state_dict()),head_tensor_sha256=tensor_hash(self.head.state_dict()),endpoint_sha256=sha(file),camera_order=self.camera_order,normalization='per-image LN64 affine=false eps1e-5',spatial_temperature=1.)
    def prepare_window(self,window):
        torch=self.torch;ims=[];states=[]
        for frame in window:
            # Copy visible arrays at the tensor boundary; source mmap remains read-only.
            import numpy as np
            frame={k:(np.array(v,copy=True) if isinstance(v,np.ndarray) else v) for k,v in frame.items()}
            v=self.pre(self.build_frame(observation=frame,ds_features=self.features,device=torch.device(self.device)))
            ims.append(torch.stack([v[k] for k in self.camera_order],dim=1));states.append(v['observation.state'])
        return torch.stack(ims,dim=1).flatten(0,2),torch.stack(states,dim=1)[0]
    def from_features(self,fmap,state):
        torch=self.torch
        image=self.normal(self.readout(fmap)).reshape(1,2,128)
        z=torch.cat([state.reshape(1,2,5),image],dim=-1).flatten(1)
        return self.stats.unnormalize(self.head(z)[0].cpu().numpy()).astype('float32')
    def chunk(self,window):
        with self.torch.inference_mode():
            images,state=self.prepare_window(window);fmap=self.backbone(images)
            return self.from_features(fmap,state)
    def synchronize(self):
        if self.device.startswith('cuda'):self.torch.cuda.synchronize()
    def close(self):
        self.backbone.cpu();self.head.cpu();self.readout.cpu()
        if self.device.startswith('cuda'):self.torch.cuda.empty_cache()

def audit():
    import numpy as np
    import torch
    import lerobot.policies.diffusion.modeling_diffusion as diffusion
    from safetensors.torch import load_file,save_file
    from lerobot.configs.policies import PreTrainedConfig
    from research.readout_full_cost_20261017 import load_arrays
    from research.skill_recovery import teacher_feature_bridge as bridge
    if (OUT/'NUMERICAL_IDENTITY.json').exists():raise FileExistsError('preserve existing audit')
    torch.set_num_threads(4);torch.cuda.init();started=time.monotonic()
    c=read(ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json')
    # The audit uses two fixed train windows per origin (0 and 31) and no held-out pool.
    before={p:sha(p) for p in c['input_hashes_before']}
    if before!=c['input_hashes_before']:raise ValueError('original inputs have drifted')
    cfg=PreTrainedConfig.from_pretrained(str(ART))
    ASSETS.mkdir(exist_ok=True)
    manifest=dict(backbones={},environment={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','safetensors','mujoco')},
        diffusion_source_sha256=sha(diffusion.__file__),diffusion_source_path=diffusion.__file__,
        tolerance=dict(features_atol=1e-6,physical_actions_atol_m=1e-7,rtol=0),
        fixed_train_window_indices=[0,31],cache_binding={},historical_process_identity='UNKNOWN: post-hoc reconstruction is not live-process proof')
    teacher=load_file(str(ART/'encoder.safetensors'))
    meter=read(ROOT/'reports/readout_pilot_preparation_20261017/METER_RESULT.json')
    for origin in ('task','random42001'):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42001);encoder=diffusion.DiffusionRgbEncoder(cfg)
        if origin=='task':encoder.backbone.load_state_dict({k[len('backbone.'):]:v for k,v in teacher.items() if k.startswith('backbone.')},strict=True)
        state=encoder.backbone.cpu().state_dict();h=tensor_hash(state)
        if h!=meter['cache'][origin]['backbone_tensor_sha256']:raise ValueError('rebuilt backbone not equal metered full tensors/buffers')
        asset=ASSETS/f'{origin}.safetensors'
        save_file(state,str(asset))
        manifest['backbones'][origin]=dict(path=asset.relative_to(ROOT).as_posix(),file_sha256=sha(asset),tensor_sha256=h,tensors_including_buffers=len(state),matches_original_meter_full_state=True)
        path=ROOT/'reports/readout_full_cost_20261017'/f'{origin}_train_backbone_cache.npz'
        expected=next(r['sha256'] for r in read(ROOT/'reports/readout_full_cost_20261017/FULL_CACHE_RESULT.json')['extraction'] if r['origin']==origin and r['split']=='train')
        if sha(path)!=expected:raise ValueError('feature cache SHA')
        manifest['cache_binding'][origin]=dict(path=path.relative_to(ROOT).as_posix(),sha256=expected)
    checks=[];warning_list=[]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        for origin in ('task','random42001'):
            with np.load(ROOT/'reports/readout_full_cost_20261017'/f'{origin}_train_backbone_cache.npz') as z:
                maps=z['maps'];joints=z['states']
            for kind in ('GAP','spatial'):
                for seed in (6101,6102):
                    server=VerifiedServer(origin,kind,seed,manifest)
                    errors=[]
                    for idx in (0,31):
                        w=c['train_windows'][idx];a=load_arrays(w['folder']);window=bridge.window_observation(a,w['anchor'])
                        with torch.inference_mode():
                            images,live_state=server.prepare_window(window)
                            fmap=server.backbone(images)
                            offline_map=torch.from_numpy(maps[idx].copy()).to('cuda');offline_state=torch.from_numpy(joints[idx].copy()).to('cuda')
                            direct=server.from_features(fmap,live_state);cached=server.from_features(offline_map,offline_state)
                        err=dict(index=idx,feature_maxabs=float(np.abs(fmap.cpu().numpy()-maps[idx]).max()),joint_maxabs=float(np.abs(live_state.cpu().numpy()-joints[idx]).max()),physical_action_maxabs_m=float(np.abs(direct-cached).max()))
                        err['pass']=err['feature_maxabs']<=1e-6 and err['joint_maxabs']==0 and err['physical_action_maxabs_m']<=1e-7
                        errors.append(err)
                    checks.append(dict(origin=origin,readout=kind,seed=seed,identity=server.identity,checks=errors,posthoc_only=True))
                    server.close()
        warning_list=[str(w.message) for w in captured]
    if any(sha(p)!=h for p,h in before.items()):raise ValueError('source input changed during audit')
    result=dict(status='PASS_POSTHOC_IDENTITY_RECONSTRUCTION' if all(e['pass'] for cell in checks for e in cell['checks']) else 'FAIL_NUMERICAL_IDENTITY',
        activity_s=time.monotonic()-started,checks=checks,manifest=manifest,warnings=warning_list,
        new_optimizer_updates=0,new_physics=0,new_roots=0,new_teacher_queries=0,historical_online_proof=False,
        historical_task_qualification='UNKNOWN_UNTIL_PLANNER_ACCEPTS_LIMITED_RECONSTRUCTION',historical_random_qualification='EXCLUDED_ONLINE_BACKBONE_NOT_SEEDED')
    write(OUT/'BACKBONE_ASSET_MANIFEST.json',manifest);write(OUT/'NUMERICAL_IDENTITY.json',result)
    print(json.dumps(dict(status=result['status'],activity_s=result['activity_s'],checks=len(checks),max_feature_error=max(e['feature_maxabs'] for cell in checks for e in cell['checks']),max_action_error=max(e['physical_action_maxabs_m'] for cell in checks for e in cell['checks']),historical_online_proof=False,warnings=warning_list),indent=2))

if __name__=='__main__':audit()
