from pathlib import Path
from collections import Counter
import numpy as np
from research.skill_recovery import common,rollout,teacher_feature_bridge as bridge
from research.baseline_stability.compute import SeededServer
from research.baseline_stability.config import decide
from research.perception_lifecycle.probe import bound_release,camera_stats
from research import lane_provenance
from research.fte_followup.recovery_validation import ResetGuard,paired_effect
from research.p1_closeout.runtime import Budget,progress

class HealthyServer:
    def __init__(self,inner,threshold):self.inner=inner;self.threshold=threshold;self.observations=[]
    def begin_episode(self):self.observations=[]
    def chunk(self,window):
        cameras=[{key:camera_stats(frame[key],self.threshold) for key in ('cam_top','cam_side')} for frame in window]
        if not all(s['healthy'] for frame in cameras for s in frame.values()):raise ValueError('N10 camera health failed; do not score as policy failure')
        self.observations.append(cameras);return self.inner.chunk(window)
    def synchronize(self):self.inner.synchronize()
    def close(self):
        teacher=self.inner.teacher;backend=teacher._server.backend
        if backend is not None:bound_release(backend);teacher._server.backend=None

def execute(cfg,run,*,backend_factory=None,server_factory=None):
    from spatial.backend import RealBackend
    run=Path(run);root=run.parent;budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick()
    backend=(backend_factory or RealBackend)('cuda');rows={};summary={};done=0
    try:
        for model in cfg['models']:
            server=None
            try:
                for pool,item in cfg['pools'].items():
                    values=[]
                    for entry in item['resets']:
                        budget.tick();key=f'{model}|{pool}|{entry["seed"]}';saved=common.episode_unit(run,'evaluation',key)
                        if saved:
                            row,arrays=saved
                            if row['initial_state_sha256']!=entry['initial_state_sha256'] or not row.get('camera_health_all_valid'):raise ValueError('N10 committed camera/state validity drift')
                            if not lane_provenance.reconcile(arrays)['matches']:raise ValueError('N10 lane provenance drift')
                        else:
                            if server is None:
                                if server_factory:inner=server_factory(model)
                                elif model.startswith('old_'):
                                    e=cfg['endpoints'][model.split('_')[1]];old=Path(e['run'])
                                    inner=bridge.FTE6Server(common.read_json(old/'BRIDGE_CONFIG.json'),e['checkpoint'],device='cuda',run_dir=old)
                                else:inner=SeededServer(cfg,Path(cfg['trained'][model]['run']),'cuda')
                                server=HealthyServer(inner,cfg['camera_health'])
                            server.begin_episode();guard=ResetGuard(backend,entry['initial_state_sha256'])
                            def callback(event):
                                budget.tick();progress(root,'N10 camera-validated H6',episodes_done=done,episodes_planned=cfg['episodes'],model=model,pool=pool,seed=entry['seed'],episode_step=event['step'])
                            callback,capture=lane_provenance.instrument(callback)
                            row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],mode='h6',
                                horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                            arrays,proof=lane_provenance.finalize(capture,arrays)
                            if not row['valid']:raise ValueError('N10 invalid physical reset')
                            minimum=min(s['std'] for frames in server.observations for frame in frames for s in frame.values())
                            row.update(model=model,pool=pool,initial_state_sha256=entry['initial_state_sha256'],provenance=proof,
                                camera_health_all_valid=True,camera_windows=len(server.observations),camera_min_std=minimum,camera_receipts=server.observations)
                            common.episode_unit(run,'evaluation',key,row=row,arrays=arrays)
                        values.append(row);done+=1;progress(root,'N10 camera-validated H6',episodes_done=done,episodes_planned=cfg['episodes'],model=model,pool=pool)
                    label=f'{model}|{pool}';rows[label]=values;summary[label]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':sum(not r['valid'] for r in values),
                        'camera_health_all_valid':all(r['camera_health_all_valid'] for r in values),
                        'min_camera_std':min(r['camera_min_std'] for r in values),
                        'failure_stages':dict(Counter(r['stage'] for r in values if not r['success'])),
                        'reached_near_count':sum(r['reached_near'] for r in values),'closed_angle_count':sum(r['closed_angle'] for r in values),
                        'mean_chunk_calls':float(np.mean([r['generations'] for r in values])),'mean_wall_s':float(np.mean([r['wall_s'] for r in values]))}
            finally:
                if server is not None:server.close()
                import gc,torch
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        effects={f'{s}|{p}':paired_effect(rows[f'old_{s}|{p}'],rows[f'seeded_{s}|{p}']) for s in cfg['seeds'] for p in cfg['pools']}
        budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'summary':summary,'contrasts':effects,'reading':decide(cfg,summary),
            'episodes':done,'training_updates':0,'teacher_action_queries':0,'scope':cfg['scope']};common.write_json(run/'RESULT.json',result);return result
    finally:bound_release(backend)
