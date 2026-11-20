"""N8 offline evidence audit and H6 evaluation. Scientific workers require manual dispatch."""
from collections import Counter
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge, rollout
from research.p1_closeout.runtime import Budget
from research.f4_learning.dense_cache import load_pool
from research.fte_followup.recovery_validation import ResetGuard, paired_effect
from research import lane_provenance
from . import training, config

def audit(cfg,run,update_progress):
    import ast, torch
    run=Path(run); run.mkdir(parents=True,exist_ok=True); budget=Budget(run,cfg['caps_hours']['audit']); budget.tick()
    source=config.ROOT/'research/f4_learning/train.py'
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    calls=[ast.unparse(n.func) for n in ast.walk(functions[0]) if isinstance(n,ast.Call)]
    seeded_calls=sorted(set(calls)&{'random.seed','np.random.seed','torch.manual_seed','torch.cuda.manual_seed_all'})
    models={f'old_{seed}':entry['checkpoint'] for seed,entry in cfg['endpoints'].items()}
    for name in ('uniform_dense_6101','uniform_dense_6102','execution_aligned_6101','execution_aligned_6102'):
        root=config.ROOT/'runs/f4_learning_20261010/training'/name
        pointer=common.read_json(root/'CHECKPOINT.json')['current']; path=root/pointer['file']
        if common.sha256_file(path)!=pointer['sha256']: raise ValueError('F4 endpoint drift')
        models[name]=str(path)
    metrics={}; torch.set_num_threads(4)
    for split in ('train','validation'):
        pool=load_pool(cfg['dense_cache'],split); z=torch.as_tensor(pool['z']); y=torch.as_tensor(pool['labels'])
        for name, path in models.items():
            saved=torch.load(path,map_location='cpu',weights_only=False)
            head=bridge.build_head(z.shape[-1],{'head':cfg['head']}); head.load_state_dict(saved['head']); head.eval()
            total=np.zeros(6); count=0
            with torch.inference_mode():
                for low in range(0,len(z),128):
                    budget.tick(); pred=head(z[low:low+128].reshape(-1,z.shape[-1])).reshape(-1,6,6,2)
                    error=(pred-y[low:low+128]).abs()
                    if not torch.isfinite(error).all(): raise ValueError('nonfinite audit prediction')
                    total+=error.sum(dim=(0,1,3)).numpy(); count+=len(error)*6*2
            metrics[f'{name}|{split}']={'mean_absolute_normalized_error_by_lane':(total/count).tolist(),'groups':len(z)}
            update_progress(audit_models_done=len(metrics),audit_models_planned=len(models)*2)
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'metrics':metrics,
            'f4_train_seed_calls_in_source':seeded_calls,
            'f4_initialization_explicitly_seeded':bool(seeded_calls),
            'limitation':'source lacks explicit init seeding; it does not reveal the actual old RNG state or establish the cause of failure',
            'new_episodes':0,'new_training_updates':0}
    budget.tick(); common.write_json(run/'RESULT.json',result); return result

class SeededServer:
    def __init__(self,cfg,run,device):
        import torch
        run=Path(run); result=common.read_json(run/'RESULT.json'); payload,item=training.load_checkpoint(run)
        if result['updates']!=cfg['train']['updates'] or result['endpoint_sha256']!=item['sha256']: raise ValueError('endpoint not qualified')
        self.device=device; self.torch=torch
        self.head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
        self.head.load_state_dict(payload['head']); self.head.eval()
        self.stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
        self.teacher=bridge.TeacherConditioningServer(bridge.load_protocol(),device=device); self.teacher.load()
    def chunk(self,window):
        z=self.teacher.conditioning(window)
        with self.torch.inference_mode(): value=self.head(self.torch.as_tensor(z,device=self.device)[None])[0].cpu().numpy()
        out=self.stats.unnormalize(value).astype('float32')
        if not np.isfinite(out).all(): raise ValueError('nonfinite N8 action')
        return out
    def synchronize(self):
        if self.device.startswith('cuda'): self.torch.cuda.synchronize()
    def close(self): self.teacher.close()

def evaluate(cfg,run,update_progress,*,device='cuda',backend_factory=None,server_factory=None):
    from spatial.backend import RealBackend
    run=Path(run); run.mkdir(parents=True,exist_ok=True); budget=Budget(run,cfg['caps_hours']['evaluation']); budget.tick()
    backend=(backend_factory or RealBackend)(device); summary={}; rows={}; done=0
    try:
        for model in cfg['models']:
            server=None
            try:
                for pool_name,pool in cfg['pools'].items():
                    values=[]
                    for entry in pool['resets']:
                        budget.tick(); key=f'{model}|{pool_name}|{entry["seed"]}'
                        saved=common.episode_unit(run,'evaluation',key)
                        if saved:
                            row,arrays=saved
                            if row['initial_state_sha256']!=entry['initial_state_sha256'] or not lane_provenance.reconcile(arrays)['matches']: raise ValueError('saved N8 episode identity drift')
                        else:
                            if server is None:
                                if server_factory: server=server_factory(model)
                                elif model.startswith('old_'):
                                    endpoint=cfg['endpoints'][model.split('_')[1]]; old=Path(endpoint['run'])
                                    server=bridge.FTE6Server(common.read_json(old/'BRIDGE_CONFIG.json'),endpoint['checkpoint'],device=device,run_dir=old)
                                else: server=SeededServer(cfg,config.RUN/'training'/model,device)
                            guard=ResetGuard(backend,entry['initial_state_sha256'])
                            def callback(event):
                                budget.tick(); update_progress(episodes_done=done,episodes_planned=cfg['episodes'],model=model,pool=pool_name,reset_seed=entry['seed'],episode_step=event['step'])
                            callback,capture=lane_provenance.instrument(callback)
                            row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                                inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                            arrays,provenance=lane_provenance.finalize(capture,arrays)
                            if not row['valid']: raise ValueError('N8 invalid physical reset')
                            row.update(model=model,pool=pool_name,reset_seed=entry['seed'],initial_state_sha256=entry['initial_state_sha256'],provenance=provenance)
                            common.episode_unit(run,'evaluation',key,row=row,arrays=arrays)
                        values.append(row); done+=1
                        update_progress(episodes_done=done,episodes_planned=cfg['episodes'],model=model,pool=pool_name)
                    label=f'{model}|{pool_name}'; rows[label]=values
                    summary[label]={'count':len(values),'successes':sum(v['success'] for v in values),'invalid':sum(not v['valid'] for v in values),
                        'mean_chunk_calls':float(np.mean([v.get('generations',0) for v in values])),
                        'mean_episode_wall_s':float(np.mean([v.get('wall_s',0) for v in values])),
                        'reached_near_count':sum(bool(v.get('reached_near')) for v in values),
                        'closed_angle_count':sum(bool(v.get('closed_angle')) for v in values),
                        'failure_stages':dict(Counter(v['failure_stage'] if 'failure_stage' in v else v.get('stage','unknown') for v in values if not v['success']))}
            finally:
                if server is not None:
                    if hasattr(server,'close'): server.close()
                    elif hasattr(server,'teacher'): server.teacher.close()
                import torch, gc
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
        effects={f'{seed}|{pool}':paired_effect(rows[f'old_{seed}|{pool}'],rows[f'seeded_{seed}|{pool}']) for seed in cfg['seeds'] for pool in cfg['pools']}
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'summary':summary,'contrasts':effects,'reading':config.decide(cfg,summary),
                'episodes':done,'scope':cfg['scope'],'new_teacher_queries':0,'new_states':0}
        budget.tick(); common.write_json(run/'RESULT.json',result); return result
    finally: backend.close()
