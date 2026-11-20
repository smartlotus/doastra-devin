"""Instrument the qualified trainer; real neural code and real Adam updates only."""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from research.smolvla_repair_20261018 import core as c

PLAN = ROOT / 'plans/20261018_smolvla_training_smoke_v2'
OUT = ROOT / 'reports/smolvla_training_smoke_20261018_v2'
RUN = ROOT / 'runs/smolvla_training_smoke_20261018_v2'
CONTRACT = PLAN / 'CONTRACT.json'


def dump(path, obj, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open('x', encoding='utf8') as f: json.dump(obj, f, indent=2); f.write('\n')
    else:
        tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf8')
        os.replace(tmp, path)


def bootstrap():
    c.offline_environment()
    for key, suffix in {'CUDA_CACHE_PATH': 'cuda', 'TORCH_EXTENSIONS_DIR': 'torch_extensions',
                        'MPLCONFIGDIR': 'matplotlib', 'TEMP': 'tmp', 'TMP': 'tmp', 'TMPDIR': 'tmp',
                        'NUMBA_CACHE_DIR': 'numba'}.items():
        path = ROOT / '.runtime/smolvla_training_smoke' / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def group(name):
    if '.vlm.' in name: return 'frozen_vlm'
    if '.lm_expert.' in name: return 'action_expert'
    for term in ('state_proj', 'action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out'):
        if term in name: return term
    raise ValueError('Unclassified parameter: ' + name)


def live_resources():
    import psutil
    lock = ROOT / '.runtime/campaign.lock'
    ownership = json.loads(lock.read_text(encoding='utf8')) if lock.exists() else None
    owner_alive = False
    if ownership:
        try: owner_alive = abs(psutil.Process(ownership['pid']).create_time() - ownership['created']) < .01
        except psutil.NoSuchProcess: pass
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    return {'observed': time.time(), 'available_ram': psutil.virtual_memory().available,
            'free_disk': psutil.disk_usage(str(ROOT)).free, 'campaign_lock': ownership,
            'campaign_owner_alive': owner_alive, 'gpu_free_MiB_util_percent': gpu}


def ensure_resources(contract):
    import psutil
    resource = live_resources()
    if resource['campaign_owner_alive']: raise RuntimeError('Another research campaign owns GPU/rendering')
    # Never remove stale locks here: the existing ProjectLock will verify identity.
    free, util = map(int, resource['gpu_free_MiB_util_percent'].split(','))
    if free < contract['resource_min']['gpu_free_MiB']: raise RuntimeError('Insufficient GPU headroom')
    if resource['available_ram'] < contract['resource_min']['available_ram_bytes']: raise RuntimeError('Insufficient host RAM')
    if resource['free_disk'] < contract['resource_min']['free_disk_bytes']: raise RuntimeError('Insufficient checkpoint disk')
    others = []
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid == os.getpid() or 'python' not in (p.info['name'] or '').lower(): continue
        cmd = p.info['cmdline'] or []
        if '-m' in cmd:
            module = cmd[cmd.index('-m') + 1]
            if module.startswith('research.') and module != __name__:
                others.append({'pid': p.pid, 'created': p.create_time(), 'module': module})
    if others: raise RuntimeError('Other research worker active: ' + repr(others))
    return resource


class TrainingAudit:
    def __init__(self, contract, torch):
        self.contract, self.torch = contract, torch
        self.policy = None
        self.initial, self.last_hashes = {}, {}
        self.steps, self.pending, self.batches = [], None, []
        self.losses, self.mask = None, None
        self.actual_step_calls = 0
        self.before_infer = None

    def bind(self, policy):
        self.policy = policy
        for name, param in policy.named_parameters():
            self.initial[name] = c.tensor_sha(param)
        self.last_hashes = dict(self.initial)
        dump(RUN / 'INITIAL_PARAMETERS.json', self.initial, True)
        def before(module, args, kwargs):
            b = args[0] if args else kwargs['batch']
            self.batches.append({'index': b['index'].detach().cpu().tolist(),
                                 'action_is_pad': b['action_is_pad'].detach().cpu().tolist(),
                                 'action_shape': list(b['action'].shape),
                                 'task': b.get('task')})
        native_forward = policy.forward
        def observed_forward(*args, **kwargs):
            before(policy, args, kwargs)
            return native_forward(*args, **kwargs)
        policy.forward = observed_forward

    def loss(self, original, losses, action_dim, is_pad):
        torch = self.torch
        if action_dim != 2 or is_pad is None: raise RuntimeError('Missing real XY/mask loss contract')
        actual = original(losses, action_dim, is_pad)
        valid = ~is_pad
        expected = (losses[..., :2] * valid.unsqueeze(-1)).sum((1,2)) / (valid.sum(1) * 2)
        if not torch.equal(actual, expected): raise RuntimeError('Full path loss differs from explicit XY/mask reduction')
        losses.retain_grad()
        self.losses, self.mask = losses, is_pad.detach()
        self.pending = {'forward_loss': float(actual.mean().detach()),
                        'loss_tensor_shape': list(losses.shape), 'valid_timesteps': valid.sum(1).tolist(),
                        'padded_timesteps': is_pad.sum(1).tolist(),
                        'all_32dim_unmasked_mean': float(losses.detach().mean()),
                        'full_path_xy_mask_reduction_equal': True}
        return actual

    def before_step(self, optimizer):
        torch = self.torch
        if self.actual_step_calls >= self.contract['optimizer_updates']: raise RuntimeError('Optimizer cap')
        if self.pending is None or not math.isfinite(self.pending['forward_loss']): raise RuntimeError('Nonfinite loss')
        if self.losses.grad is None: raise RuntimeError('No gradient on actual neural loss')
        grad = self.losses.grad
        ignored_dims = float(grad[..., 2:].abs().max())
        padded_max = float(grad[self.mask].abs().max()) if self.mask.any() else 0.
        expected = (~self.mask).unsqueeze(-1).expand_as(grad).clone()
        expected[..., 2:] = False
        if ignored_dims != 0 or padded_max != 0 or not torch.count_nonzero(grad[..., :2]):
            raise RuntimeError('Full-path loss gradient leaked to ignored labels')
        groups = {}
        for name, param in self.policy.named_parameters():
            cat = group(name)
            row = groups.setdefault(cat, {'tensors':0, 'gradient_tensors':0, 'nonzero_gradient_tensors':0, 'gradient_squared_norm':0.})
            row['tensors'] += 1
            if param.grad is not None:
                if not torch.isfinite(param.grad).all(): raise RuntimeError('Nonfinite parameter gradient: ' + name)
                row['gradient_tensors'] += 1
                row['nonzero_gradient_tensors'] += int(bool(torch.count_nonzero(param.grad)))
                row['gradient_squared_norm'] += float(param.grad.detach().double().square().sum())
            if cat == 'frozen_vlm' and (param.requires_grad or param.grad is not None): raise RuntimeError('Frozen VLM received gradient')
        for cat,row in groups.items():
            if cat != 'frozen_vlm' and not row['nonzero_gradient_tensors']: raise RuntimeError('No live gradient: ' + cat)
            row['gradient_norm_after_native_clip'] = math.sqrt(row.pop('gradient_squared_norm'))
        self.pending.update(groups=groups, ignored_dimension_gradient_max=ignored_dims,
                            padded_timestep_gradient_max=padded_max,
                            optimizer_lr=optimizer.param_groups[0]['lr'], batch=self.batches[-1])
        if optimizer.param_groups[0]['lr'] <= 0: raise RuntimeError('Zero LR would not verify parameter update')
        dump(RUN / 'PENDING_UPDATE.json', {'next_update':self.actual_step_calls+1,'status':'RESERVED',**self.pending})

    def after_step(self, optimizer):
        self.actual_step_calls += 1
        hashes, changed = {}, {}
        for name, param in self.policy.named_parameters():
            if not self.torch.isfinite(param).all(): raise RuntimeError('Nonfinite updated parameter')
            hashes[name] = c.tensor_sha(param)
            if group(name) == 'frozen_vlm' and hashes[name] != self.initial[name]: raise RuntimeError('Frozen VLM changed')
            if hashes[name] != self.last_hashes[name]: changed[name] = group(name)
        counts = {}
        for cat in changed.values(): counts[cat] = counts.get(cat, 0) + 1
        for cat in self.pending['groups']:
            if cat != 'frozen_vlm' and not counts.get(cat): raise RuntimeError('No actual update: ' + cat)
        self.pending.update(optimizer_update=self.actual_step_calls, changed_by_group=counts,
                            changed_parameter_names=list(changed), frozen_vlm_unchanged=True)
        self.steps.append(self.pending)
        self.last_hashes = hashes
        dump(RUN / f'UPDATE_{self.actual_step_calls:02}.json', self.pending, True)
        dump(RUN / 'PENDING_UPDATE.json', {'status':'COMMITTED','optimizer_update':self.actual_step_calls})
        dump(OUT / 'TRAINING_EVIDENCE.json', {'updates':self.steps,'actual_optimizer_calls':self.actual_step_calls})
        print(f'[audit] committed real optimizer update {self.actual_step_calls}, loss={self.pending["forward_loss"]:.8g}',flush=True)
        self.pending, self.losses, self.mask = None, None, None


def real_training(contract):
    import torch
    import lerobot.datasets.lerobot_dataset as dataset_module
    from unittest.mock import patch
    from research.smolvla_repair_20261018 import smolvla_train_clean as trainer
    original_dataset, original_adam = dataset_module.LeRobotDataset, torch.optim.Adam
    original_load, original_loss = c.load_pretrained, c.masked_task_loss
    audit = TrainingAudit(contract, torch)
    class RealDatasetSubset(torch.utils.data.Subset):
        def __init__(self, *args, **kwargs):
            super().__init__(original_dataset(*args, **kwargs), contract['dataset_indices'])
    def bind_load(*args, **kwargs):
        policy, report = original_load(*args, **kwargs)
        audit.bind(policy)
        return policy, report
    class AuditedAdam(original_adam):
        def step(self, closure=None):
            audit.before_step(self)
            result = super().step(closure)
            audit.after_step(self)
            return result
    args = ['smolvla_train_clean', '--contract',str(CONTRACT),'--run-id',RUN.name,
            '--output-dir',str(RUN.parent),'--training-steps',str(contract['optimizer_updates']),
            '--batch-size','1','--warmup-steps','0','--log-freq','1','--heartbeat-seconds','1',
            '--device',contract['device'],'--seed',str(contract['seed']),'--lr',str(contract['learning_rate'])]
    dump(OUT / 'ACTUAL_TRAINER_CALL.json', {'argv':args,'contract_sha256':c.file_sha(CONTRACT),
          'instrumentation':'Real dataset Subset; observe native loss/gradients and Adam before/after, no neural stub/no alternative loss'}, True)
    with patch.object(dataset_module, 'LeRobotDataset', RealDatasetSubset), patch.object(c,'load_pretrained',bind_load), \
         patch.object(c,'masked_task_loss',lambda *a,**kw:audit.loss(original_loss,*a,**kw)), \
         patch.object(torch.optim,'Adam',AuditedAdam), patch.object(sys,'argv',args):
        trainer.main()
    term = json.loads((RUN / 'terminal.json').read_text(encoding='utf8'))
    if term['status'] != 'completed' or term['updates'] != contract['optimizer_updates'] or audit.actual_step_calls != contract['optimizer_updates']:
        raise RuntimeError('Real trainer did not complete exact optimizer budget')
    if term['skips'] or term['bad_grads'] or not term['final_checkpoint']:
        raise RuntimeError('Trainer recorded skipped/bad gradients or missing save')
    if not any(r['padded_timesteps'][0] > 0 for r in audit.steps): raise RuntimeError('No real padding exercised')
    dump(RUN / 'FINAL_PARAMETERS.json', audit.last_hashes, True)
    return audit.policy, Path(term['final_checkpoint']), audit


def reload_and_check(policy, checkpoint, audit, contract):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from safetensors import safe_open
    before_config = json.loads((checkpoint / 'config.json').read_text(encoding='utf8'))
    cfg = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if cfg.device != contract['device'] or cfg.chunk_size != 16 or cfg.n_action_steps != 6:
        raise RuntimeError('Saved configuration mismatch')
    pre1, post1 = make_pre_post_processors(policy.config, dataset_stats=c.metadata().stats)
    ds = LeRobotDataset('local/so100-pusht',root=c.DATA,video_backend='pyav')
    batch = torch.utils.data.default_collate([ds[0]])
    b1 = pre1(c.canonical_batch(batch))
    # Reload processors from actual saved states; no dataset-stat replacement.
    pre2, post2 = make_pre_post_processors(cfg, pretrained_path=str(checkpoint))
    b2 = pre2(c.canonical_batch(batch))
    compared = {}
    for k,v in b1.items():
        if torch.is_tensor(v):
            compared[k] = torch.equal(v,b2[k])
            if not compared[k]: raise RuntimeError('Processor reload changed batch: '+k)
    post_probe=torch.tensor([[.3,-.7]],device=contract['device'])
    post_equal=torch.equal(post1(post_probe),post2(post_probe))
    if not post_equal: raise RuntimeError('Postprocessor reload mismatch')
    # A separately instantiated strict model; no copying live trained weights.
    loaded = c.policy_class().from_pretrained(str(checkpoint),config=cfg,strict=True,local_files_only=True)
    reloaded_hash={k:c.tensor_sha(p) for k,p in loaded.named_parameters()}
    if reloaded_hash != audit.last_hashes: raise RuntimeError('Strict reload parameter hash mismatch')
    saved_keys = []
    with safe_open(str(checkpoint/'model.safetensors'),framework='pt',device='cpu') as saved:
        state=loaded.state_dict()
        for k in saved.keys():
            if not torch.equal(state[k].detach().cpu(),saved.get_tensor(k).to(state[k].dtype)): raise RuntimeError('Serialized weight mismatch: '+k)
            saved_keys.append(k)
    # Same seeded actual neural inference on live-trained and reloaded policies.
    results=[]
    for model,pre,post in ((policy,pre1,post1),(loaded,pre2,post2)):
        torch.manual_seed(contract['inference_seed']); torch.cuda.manual_seed_all(contract['inference_seed'])
        model.eval(); model.reset()
        with torch.inference_mode():
            norm=model.select_action(pre(c.canonical_batch(batch)))
            physical=post(norm)
        results.append({'normalized':norm.cpu().tolist(),'physical':physical.cpu().tolist(),
                        'finite':bool(torch.isfinite(norm).all() and torch.isfinite(physical).all()),
                        'normalized_sha256':c.tensor_sha(norm),'physical_sha256':c.tensor_sha(physical)})
    equal=results[0]==results[1]
    if not equal or not all(r['finite'] for r in results): raise RuntimeError('Reloaded neural inference mismatch')
    # Inspect complete training-state payload with mmap to avoid another RAM copy.
    payload=torch.load(checkpoint/'train_state.pt',map_location='cpu',weights_only=False,mmap=True)
    state_verified=payload['step']==contract['optimizer_updates'] and payload['metadata']['optimizer_updates']==contract['optimizer_updates']
    optimizer_steps=[float(row['step']) for row in payload['optimizer']['state'].values()]
    if not optimizer_steps or any(v!=contract['optimizer_updates'] for v in optimizer_steps): raise RuntimeError('Optimizer moments/update counters not saved')
    state_verified &= {'model','optimizer','scheduler','rng','step','metadata'}.issubset(payload)
    if not state_verified: raise RuntimeError('Incomplete training state')
    evidence={'pass':True,'strict':True,'saved_config':before_config,'all_named_parameters_sha_equal':True,
              'serialized_tensors_equal':len(saved_keys),'processor_tensor_equality':compared,
              'postprocessor_equality':post_equal,'seeded_before_after_inference':results,
              'seeded_inference_exact_equal':equal,'optimizer_state_entries':len(optimizer_steps),
              'optimizer_steps':sorted(set(optimizer_steps)),'training_state_fields':list(payload),
              'limitations':'Saved training state verified; no resumed optimizer update or exact sampler-cursor resume tested',
              'checkpoint_files':{str(p.relative_to(checkpoint)):c.file_sha(p) for p in checkpoint.iterdir() if p.is_file()}}
    dump(OUT/'RELOAD_VERIFICATION.json',evidence,True)
    del payload
    return loaded,pre2,post2


def closed_loop(policy,pre,post,contract):
    import torch
    import numpy as np
    sys.path.insert(0,str(c.SOURCE/'work/pushT-so100/src'))
    from env_gym_ee import PushT
    env=PushT(c.XML,max_steps=3)
    records=[]
    try:
        obs,_=env.reset(seed=contract['rollout_seed'])
        policy.eval();policy.reset()
        torch.manual_seed(contract['rollout_seed']);torch.cuda.manual_seed_all(contract['rollout_seed'])
        dump(RUN/'ROLLOUT_INITIAL.json',{'seed':contract['rollout_seed'],'qpos':env.data.qpos.tolist(),
             'mocap':env.data.mocap_pos.tolist(),'time':float(env.data.time)},True)
        for step in range(contract['max_steps']):
            if (ROOT/'STOP').exists(): raise RuntimeError('User STOP')
            inputs=c.inference_batch(obs,pre,c.metadata().features,device=contract['device'])
            cameras={k:{'sha256':c.tensor_sha(inputs[k]),'min':float(inputs[k].min()),'max':float(inputs[k].max())} for k in c.IMAGE_KEYS}
            if any(v['max']==v['min'] for v in cameras.values()): raise RuntimeError('Constant/black renderer input')
            queue_before=len(policy._queues['action'])
            with torch.inference_mode():
                normalized=policy.select_action(inputs)
                physical=post(normalized)
            xy=physical[0].detach().cpu().numpy()
            bounds=np.array(contract['action_bounds_meters'])
            record={'step':step+1,'observation_cameras':cameras,'normalized_action':normalized.cpu().tolist(),
                    'physical_xy':xy.tolist(),'queue_before':queue_before,'queue_after':len(policy._queues['action']),
                    'time_before':float(env.data.time),'mocap_before':env.data.mocap_pos[env.mocap_id].tolist(),
                    'allowed_xy_low':bounds[0].tolist(),'allowed_xy_high':bounds[1].tolist()}
            valid=normalized.shape==(1,2) and physical.shape==(1,2) and np.isfinite(xy).all() and np.all(xy>=bounds[0]) and np.all(xy<=bounds[1])
            record['admitted']=bool(valid)
            dump(RUN/f'ROLLOUT_STEP_{step+1:02}_PROPOSED.json',record,True)
            if not valid: raise RuntimeError('Invalid/out-of-contract action; stopped before env.step, no clipping')
            obs,reward,terminated,truncated,info=env.step(xy)
            written=env.data.mocap_pos[env.mocap_id].copy()
            record.update(time_after=float(env.data.time),mocap_after=written.tolist(),
                          physical_write_equal=bool(np.allclose(written[:2],xy,rtol=0,atol=2e-8)),
                          z_unchanged=bool(written[2]==record['mocap_before'][2]),
                          terminated=bool(terminated),truncated=bool(truncated),reward=float(reward),info=info)
            if not record['physical_write_equal'] or not record['z_unchanged'] or abs(record['time_after']-record['time_before']-.1)>1e-8:
                raise RuntimeError('Physical control write/cadence mismatch')
            records.append(record)
            dump(RUN/f'ROLLOUT_STEP_{step+1:02}_EXECUTED.json',record,True)
            if terminated or truncated: break
    finally: env.close()
    result={'pass':True,'episodes':1,'policy_steps':len(records),'records':records,
            'interpretation':'Three-step interface qualification only; not a task-success-rate measurement'}
    dump(OUT/'CLOSED_LOOP.json',result,True)
    return result


def run():
    bootstrap()
    import torch
    import psutil
    from spatial.runtime import ProjectLock
    contract=json.loads(CONTRACT.read_text(encoding='utf8'))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'EXECUTION_CLAIM.json').open('x',encoding='utf8') as f:
        json.dump({'pid':os.getpid(),'created':psutil.Process().create_time(),'contract_sha256':c.file_sha(CONTRACT)},f,indent=2)
    began=time.monotonic()
    summary={'status':'RUNNING','actual_optimizer_updates':0,'final_decision':'UNKNOWN'}
    try:
        ticket=c.require_qualification()
        before=ensure_resources(contract)
        dump(OUT/'QUALIFICATION_RECHECK.json',{'valid':True,'bound_file_count':len(ticket['bound_files_sha256']),
             'prior_ticket_sha256':c.file_sha(c.REPORT/'PREFLIGHT.json'),'resources':before},True)
        bound=json.loads((PLAN/'SOURCE_FREEZE.json').read_text(encoding='utf8'))
        for path,expected in bound.items():
            if c.file_sha(path)!=expected: raise RuntimeError('Smoke source drift: '+path)
        if (ROOT/'STOP').exists(): raise RuntimeError('User STOP')
        torch.set_num_threads(contract['torch_threads'])
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('Qualified GPU/bf16 unavailable')
        torch.cuda.reset_peak_memory_stats()
        with ProjectLock(RUN):
            policy,checkpoint,audit=real_training(contract)
            summary['actual_optimizer_updates']=audit.actual_step_calls
            summary['training_pass']=True
            dump(OUT/'STATUS.json',{**summary,'stage':'reload'})
            loaded,pre,post=reload_and_check(policy,checkpoint,audit,contract)
            summary['reload_pass']=True
            # Release original model before native renderer/inference.
            audit.policy=None
            del policy,audit
            gc.collect();torch.cuda.empty_cache()
            dump(OUT/'STATUS.json',{**summary,'stage':'closed_loop'})
            result=closed_loop(loaded,pre,post,contract)
            summary.update(closed_loop_pass=result['pass'],policy_control_steps=result['policy_steps'],
                           final_decision='READY_FOR_SMALL_ADAPTATION_PILOT',status='COMPLETE')
    except BaseException as exc:
        summary.update(status='FAILED',exception=repr(exc),traceback=traceback.format_exc())
        summary['final_decision']='TRAINING_PATH_NEEDS_FIX' if 'insufficient' not in str(exc).lower() and 'resource' not in str(exc).lower() else 'UNKNOWN'
        if (RUN/'UPDATE_01.json').exists():
            summary['actual_optimizer_updates']=len(list(RUN.glob('UPDATE_*.json')))
        dump(OUT/'FAILURE.json',summary,True)
    finally:
        summary.update(elapsed_seconds=time.monotonic()-began,peak_rss_bytes=psutil.Process().memory_info().peak_wset,
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0)
        dump(OUT/'RESULT.json',summary,True)
        dump(OUT/'STATUS.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    if summary['status']!='COMPLETE': raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','resources','status'))
    args=parser.parse_args()
    if args.action=='run':run()
    elif args.action=='resources':print(json.dumps(live_resources(),indent=2))
    else:print((OUT/'STATUS.json').read_text(encoding='utf8') if (OUT/'STATUS.json').exists() else 'NOT_STARTED')
