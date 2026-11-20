"""Bounded export and serving-only equivalence/cost experiment. No simulator imports."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import deque
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
PLAN = ROOT / 'plans/20261017_standalone_fte'
OUT = ROOT / 'reports/standalone_fte_20261017'
ART = ROOT / 'data/standalone_fte_20261017'
SOURCE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
TEACHER = SOURCE / 'work/models/so100-pusht-diffusion'
RUNS = {6101: ROOT/'runs/fte_bridge_20261007', 6102: ROOT/'runs/fte_bridge_seed6102_20261008'}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, v):
    p = Path(p)
    if not p.resolve().is_relative_to(ROOT): raise ValueError('output outside project')
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f: json.dump(v, f, indent=2, allow_nan=False); f.write('\n')

def validate():
    c = read(PLAN/'CONTRACT.json')
    for name, expected in c['inputs'].items():
        if sha(name) != expected: raise ValueError('input drift: '+name)
    return c

def prepare():
    from research.skill_recovery import teacher_feature_bridge as b
    split = read(RUNS[6101]/'FTE_SPLIT.json')
    receipt = read(RUNS[6101]/'BRIDGE_CONFIG.json')['source']['receipt']
    files = [Path(__file__), Path(receipt), RUNS[6101]/'FTE_SPLIT.json',
             SOURCE/'work/data/so100-pusht/meta/info.json', TEACHER/'model.safetensors',
             SOURCE/'envs/so101/Lib/site-packages/lerobot/policies/diffusion/modeling_diffusion.py']
    files += list(TEACHER.glob('*.json')) + list(TEACHER.glob('policy*processor*.safetensors'))
    windows = []
    for entry in split['train'][:4]:
        folder = b.material_folder(receipt, entry['episode_id'])
        files += [folder/(name+'.npy') for name in ('cam_top','cam_side','joint_state')]
        windows += [dict(episode_id=entry['episode_id'], anchor=t, folder=str(folder)) for t in (0,6)]
    for run in RUNS.values():
        files += [run/'HEAD_POINTER.json', b.selected_head_checkpoint(run), run/'ACTION_STATS.json', run/'BRIDGE_CONFIG.json']
    write(PLAN/'CONTRACT.json', dict(schema='standalone-fte-serving-v1',
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; user 2026-10-17 minimal paper deployment revision',
        question='Can direct encoder/head loading preserve saved-input outputs while avoiding full-denoiser initialization?',
        seeds=[6101,6102], windows=windows, training=0, physics=0, renders=0, teacher_action_queries=0,
        fresh_processes=4, wall_cap_per_process_s=240, warmup=10, repeats=100,
        feature_atol=1e-6, physical_action_atol_m=1e-7, rtol=0,
        stop='STOP file, hash drift, equivalence failure, nonfinite output or wall cap; no result-dependent expansion',
        scope='FP32 batch-one two-frame two-camera raw-observation to physical six-action CPU array; no environment construction',
        inputs={str(p.resolve()):sha(p) for p in set(files)}))
    print('prepared')

def export():
    c = validate()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from research.skill_recovery import teacher_feature_bridge as b
    if ART.exists(): raise FileExistsError(ART)
    ART.mkdir(parents=True)
    prefix = 'diffusion.rgb_encoder.'
    with safe_open(str(TEACHER/'model.safetensors'), framework='pt', device='cpu') as f:
        weights = {k[len(prefix):]:f.get_tensor(k).contiguous() for k in f.keys() if k.startswith(prefix)}
    if not weights: raise ValueError('no encoder weights')
    save_file(weights, str(ART/'encoder.safetensors'))
    for name in ['config.json','policy_preprocessor.json','policy_postprocessor.json',
                 'policy_preprocessor_step_3_normalizer_processor.safetensors',
                 'policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
        shutil.copy2(TEACHER/name, ART/name)
    features = read(SOURCE/'work/data/so100-pusht/meta/info.json')['features']
    write(ART/'features.json', features)
    for seed, run in RUNS.items():
        payload = torch.load(b.selected_head_checkpoint(run), map_location='cpu', weights_only=False)
        save_file({k:v.contiguous() for k,v in payload['head'].items()}, str(ART/f'head_{seed}.safetensors'))
        shutil.copy2(run/'ACTION_STATS.json', ART/f'action_stats_{seed}.json')
        shutil.copy2(run/'BRIDGE_CONFIG.json', ART/f'head_config_{seed}.json')
    write(OUT/'EXPORT.json', dict(unet_instantiated=False, source_teacher=sha(TEACHER/'model.safetensors'),
        files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in ART.iterdir() if p.is_file()}))
    print('exported encoder and two heads without constructing teacher')

def verify_artifact():
    for name, pin in read(OUT/'EXPORT.json')['files'].items():
        if sha(ART/name) != pin['sha256']: raise ValueError('export drift: '+name)

class Server:
    def __init__(self, seed, standalone):
        import torch
        from safetensors.torch import load_file
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy, DiffusionRgbEncoder, DiffusionModel
        from lerobot.policies.factory import make_pre_post_processors
        from research.skill_recovery import teacher_feature_bridge as b
        self.torch = torch
        base = ART if standalone else TEACHER
        self.config = PreTrainedConfig.from_pretrained(str(base))
        self.config.device = 'cuda'
        if standalone:
            # Only the encoder constructor is called. The denoising model is never instantiated.
            encoder = DiffusionRgbEncoder(self.config)
            encoder.load_state_dict(load_file(str(ART/'encoder.safetensors')), strict=True)
            encoder.eval().to('cuda')
            self.model = SimpleNamespace(config=self.config, rgb_encoder=encoder)
            self.queues = {}
        else:
            self.policy = DiffusionPolicy.from_pretrained(str(TEACHER))
            self.policy.eval().to('cuda')
            del self.policy.diffusion.unet
            self.model = self.policy.diffusion
            torch.cuda.empty_cache()
        self.pre, _ = make_pre_post_processors(self.config, pretrained_path=str(base))
        self.features = read(ART/'features.json')
        self.head = b.build_head(266, read(ART/f'head_config_{seed}.json'))
        self.head.load_state_dict(load_file(str(ART/f'head_{seed}.safetensors')), strict=True)
        self.head.eval().to('cuda')
        self.stats = b.ActionStats(read(ART/f'action_stats_{seed}.json'))
        self.condition_function = DiffusionModel._prepare_global_conditioning
        self.standalone = standalone

    def call(self, window, return_feature=False):
        import numpy as np
        from lerobot.policies.utils import build_inference_frame, populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES
        torch = self.torch
        if self.standalone:
            queues = {k:deque(maxlen=2) for k in self.config.input_features if not k.startswith('observation.images.')}
            queues[OBS_IMAGES] = deque(maxlen=2)
        else:
            self.policy.reset(); queues = self.policy._queues
        with torch.inference_mode():
            for frame in window:
                copied = dict(frame, cam_top=np.asarray(frame['cam_top']).copy(), cam_side=np.asarray(frame['cam_side']).copy())
                raw = build_inference_frame(observation=copied, ds_features=self.features, device=torch.device('cuda'))
                tensor = self.pre(raw); tensor.pop(ACTION, None)
                tensor = dict(tensor)
                tensor[OBS_IMAGES] = torch.stack([tensor[k] for k in self.config.image_features], dim=-4)
                queues = populate_queues(queues,tensor)
            queued = {k:torch.stack(list(v),dim=1) for k,v in queues.items() if k!=ACTION and len(v)}
            z = self.condition_function(self.model,queued)[0].detach().cpu().numpy().astype(np.float32)
            predicted = self.head(torch.from_numpy(z).unsqueeze(0).to('cuda'))[0].cpu().numpy()
            physical = self.stats.unnormalize(predicted).astype(np.float32)
        if physical.shape != (6,2) or not np.isfinite(physical).all(): raise ValueError('invalid action')
        return (z, physical) if return_feature else physical

def windows(c):
    import numpy as np
    from research.skill_recovery import teacher_feature_bridge as b
    result=[]
    for w in c['windows']:
        folder=Path(w['folder'])
        a={n:np.load(folder/(n+'.npy'),mmap_mode='r') for n in ('cam_top','cam_side','joint_state')}
        result.append(b.window_observation(a,w['anchor']))
    return result

def measure(seed, standalone):
    c = validate(); verify_artifact()
    import torch
    import numpy as np
    torch.set_num_threads(4)
    torch.cuda.init(); torch.cuda.synchronize()
    started=time.perf_counter()
    mode='standalone' if standalone else 'dynamic'
    target=OUT/f'{mode}_{seed}.json'
    if target.exists(): raise FileExistsError(target)
    def guard():
        if time.perf_counter()-started>c['wall_cap_per_process_s']: raise TimeoutError('finite wall cap')
        if (ROOT/'STOP').exists() or (PLAN/'STOP').exists(): raise RuntimeError('STOP requested')
    def memory():
        torch.cuda.synchronize()
        return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    ww=windows(c)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    baseline=memory(); t=time.perf_counter(); server=Server(seed,standalone)
    torch.cuda.synchronize(); load_ms=(time.perf_counter()-t)*1000
    post_load=memory()
    times=[]
    for i in range(1+c['warmup']+c['repeats']):
        guard(); torch.cuda.synchronize(); t=time.perf_counter(); server.call(ww[0]); torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    post_calls=memory()
    zs=[]; actions=[]
    for w in ww:
        guard(); z,a=server.call(w,True); zs.append(z); actions.append(a)
    np.savez_compressed(OUT/f'{mode}_{seed}_outputs.npz',features=np.stack(zs),actions=np.stack(actions))
    warm=times[1+c['warmup']:]
    write(target,dict(seed=seed,mode=mode,status='COMPLETE',parameters=sum(p.numel() for m in (server.model.rgb_encoder,server.head) for p in m.parameters()),
        parameter_bytes=sum(p.numel()*p.element_size() for m in (server.model.rgb_encoder,server.head) for p in m.parameters()),
        load_ms=load_ms,first_call_ms=times[0],warm_p50_ms=float(np.median(warm)),warm_p95_ms=float(np.quantile(warm,.95)),
        warm_raw_ms=warm,baseline=baseline,post_load=post_load,post_calls=post_calls,torch=torch.__version__,
        device=torch.cuda.get_device_name(),wall_s=time.perf_counter()-started,
        outputs_sha256=sha(OUT/f'{mode}_{seed}_outputs.npz'),full_teacher_constructed=not standalone,
        environment_constructed=False,scope=c['scope']))
    print(read(target))

def compare():
    c=validate(); verify_artifact()
    import numpy as np
    pairs=[]
    for seed in c['seeds']:
        d=np.load(OUT/f'dynamic_{seed}_outputs.npz'); s=np.load(OUT/f'standalone_{seed}_outputs.npz')
        f=float(np.max(np.abs(d['features']-s['features'])))
        a=float(np.max(np.abs(d['actions']-s['actions'])))
        pairs.append(dict(seed=seed,windows=len(d['actions']),feature_max_abs=f,action_max_abs_m=a,
                          pass_equivalence=f<=c['feature_atol'] and a<=c['physical_action_atol_m']))
    result=dict(status='PASS' if all(p['pass_equivalence'] for p in pairs) else 'FAIL',pairs=pairs,
                limitations='finite saved-input equivalence only; no new closed-loop behavior or deployment to another device verified')
    write(OUT/'EQUIVALENCE.json',result); print(result)

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['prepare','export','measure','compare']); p.add_argument('--seed',type=int,choices=[6101,6102]); p.add_argument('--standalone',action='store_true'); args=p.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='export': export()
    elif args.command=='measure': measure(args.seed,args.standalone)
    else: compare()

if __name__=='__main__': main()
