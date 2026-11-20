"""Fixed-endpoint F4 evaluation on one fresh shared home-state pool."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state
from research.p1_closeout import contract as p1_contract
from research.p1_closeout.runtime import Budget, Paused, progress

def _checkpoint(run, cfg):
    import torch
    run = Path(run); result = common.read_json(run / 'RESULT.json')
    pointer = common.read_json(run / 'CHECKPOINT.json'); current = pointer['current']; path = run / current['file']
    if result['status'] != 'COMPLETE' or int(result['updates']) != int(cfg['train']['updates']): raise ValueError('F4 endpoint incomplete')
    if common.sha256_file(path) != current['sha256'] or result['checkpoint_sha256'] != current['sha256']: raise ValueError('F4 endpoint drift')
    return result, torch.load(path, map_location='cpu', weights_only=False)

class F4Server:
    def __init__(self, cfg, run, *, feature_dim, device='cuda'):
        import torch
        result, payload = _checkpoint(run, cfg); self.device=device; self.torch=torch
        self.head=bridge.build_head(int(feature_dim), cfg['fte_bridge']).to(device); self.head.load_state_dict(payload['head']); self.head.eval()
        self.teacher=bridge.TeacherConditioningServer(bridge.load_protocol(),device=device); self.teacher.load()
        self.stats=bridge.ActionStats(common.read_json(cfg['action_stats'])); self.name=f"{result['arm']}_{result['seed']}"
    def chunk(self, window):
        z=self.teacher.conditioning(window)
        with self.torch.inference_mode(): out=self.head(self.torch.as_tensor(z,device=self.device)[None])[0].detach().cpu().numpy()
        value=self.stats.unnormalize(out).astype('float32')
        if not np.isfinite(value).all(): raise ValueError('non-finite F4 action chunk')
        return value
    def synchronize(self):
        if self.device.startswith('cuda') and self.torch.cuda.is_available(): self.torch.cuda.synchronize()
    def close(self): self.teacher.close()

def _close(server):
    if server is not None and hasattr(server,'close'): server.close()
    import gc, torch
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def _materialize(cfg, run, backend):
    path=Path(run)/'RESETS_MATERIALIZED.json'
    if path.exists():
        payload=common.read_json(path)
        if payload.get('base_seed') != cfg['evaluation']['new_base_seed'] or len(payload['resets']) != cfg['evaluation']['states']: raise ValueError('F4 reset identity drift')
        return payload
    payload=rollout.materialize_dev_resets(backend,count=cfg['evaluation']['states'],base_seed=cfg['evaluation']['new_base_seed'],max_probe=cfg['evaluation']['max_probe'],condition=common.condition_for_cell('home'))
    for entry in payload['resets']:
        backend.reset(common.condition_for_cell('home'),entry['seed']); entry['initial_state_sha256']=physical_initial_state(backend)[0]
    payload.update(purpose='fresh shared development home states; no checkpoint selection',contract_digest=cfg['digest']); common.write_json(path,payload); return payload

def run(cfg, root_run, *, device='cuda'):
    from spatial.backend import RealBackend
    root_run=Path(root_run); eval_root=root_run/'evaluation'; eval_root.mkdir(parents=True,exist_ok=True); budget=Budget(eval_root,cfg['caps']['evaluation_hours']); backend=RealBackend(device)
    try:
        payload=_materialize(cfg,eval_root,backend); feature_dim=int(common.read_json(Path(cfg['dense_cache'])/'MANIFEST.json')['feature_dim']); models={}
        for arm in cfg['arms']:
            for seed in cfg['seeds']:
                models[f'{arm}_{seed}']=(root_run/'training'/f'{arm}_{seed}','h6'); models[f'{arm}_{seed}_te']=(root_run/'training'/f'{arm}_{seed}','h1_te')
        models.update({'old_fte_6101':(p1_contract.FTE_RUNS[0],'h6'),'old_fte_6102':(p1_contract.FTE_RUNS[1],'h6')})
        summary={}
        for name,(model_run,mode) in models.items():
            child=eval_root/name; child.mkdir(parents=True,exist_ok=True); rows=[]; server=None
            try:
                for entry in payload['resets']:
                    key=f'{name}|{entry["seed"]}'; saved=common.episode_unit(child,'evaluation',key)
                    if saved: rows.append(saved[0]); continue
                    budget.tick()
                    if server is None:
                        if name.startswith('old_fte_'):
                            idx=0 if name.endswith('6101') else 1; old=p1_contract.FTE_RUNS[idx]; bridge_cfg=common.read_json(old/'BRIDGE_CONFIG.json')
                            checkpoint=bridge.selected_head_checkpoint(old); server=bridge.FTE6Server(bridge_cfg,checkpoint,device=device,run_dir=old)
                        else: server=F4Server(cfg,model_run,feature_dim=feature_dim,device=device)
                    guard=ResetGuard(backend,entry['initial_state_sha256'])
                    def callback(event):
                        budget.tick(); progress(child,name,episodes_done=len(rows),episodes_planned=len(payload['resets']),seed=entry['seed'],episode_step=event['step'])
                        progress(eval_root.parent,name,current_run=str(child),episodes_done=len(rows),episodes_planned=len(payload['resets']),seed=entry['seed'],episode_step=event['step'])
                    row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],mode=mode,horizon=6,executed_length=6,max_steps=1000,record_images=False,on_replan=callback)
                    if not row['valid']: raise ValueError('evaluation reset fingerprint mismatch')
                    row.update(model=name,mode=mode,initial_state_sha256=entry['initial_state_sha256']); common.episode_unit(child,'evaluation',key,row=row,arrays=arrays); rows.append(row)
            finally: _close(server)
            summary[name]={'episodes':len(rows),'successes':sum(int(r['success']) for r in rows)}
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'resets':len(payload['resets']),'models':summary,'scientific_scope':'F4 development evaluation; no independent confirmation or novelty claim'}; common.write_json(eval_root/'RESULT.json',result); return result
    except Paused: return None
    finally: backend.close()
