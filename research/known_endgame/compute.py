from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge,rollout
from research.baseline_stability import training as baseline
from research.baseline_stability.compute import SeededServer
from research.late_supervision import training as matched
from research.late_reachability.evaluate import ReplayThen
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.p1_closeout.runtime import Budget,Paused,progress
from research import lane_provenance
from . import config

def features(cfg,run):
    run=Path(run);budget=Budget(run,cfg['caps_hours']['features']);budget.tick();z=[];labels=[];seeds=[];bindings=[]
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    for q in cfg['queries']:
        budget.tick();cached=common.episode_unit(cfg['cached_features'],'features',str(q['attempt']))
        if cached is None or cached[0]['query_sha256']!=q['sha256'] or common.sha256_file(q['path'])!=q['sha256']:raise ValueError('N18 feature/input SHA mismatch')
        with np.load(q['path'],allow_pickle=False) as raw:
            target=stats.normalize(raw['label']).astype(np.float32)
            if not np.array_equal(target,cached[1]['label']):raise ValueError('N18 cached action normalization mismatch')
        vector=cached[1]['z']
        if vector.shape!=(cfg['feature_dim'],) or not np.isfinite(vector).all():raise ValueError('N18 feature shape/finite mismatch')
        z.append(vector);labels.append(target);seeds.append(q['reset_seed']);bindings.append({'attempt':q['attempt'],'input_sha256':q['sha256']})
    common.atomic_npz(run/'FEATURES.npz',z=np.stack(z),labels=np.stack(labels),reset_seeds=np.asarray(seeds,dtype=np.int64))
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'samples':len(z),'feature_sha256':common.sha256_file(run/'FEATURES.npz'),
        'source_encoder':'frozen teacher-conditioning code/weights, same input SHA and same action normalization','bindings':bindings,'teacher_action_queries':0}
    budget.tick();common.write_json(run/'RESULT.json',result);return result

def fit_mm(cfg,payload,z,labels):
    import torch
    torch.set_num_threads(4);head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']});head.load_state_dict(payload['head']);head.eval()
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with torch.inference_mode():prediction=head(torch.as_tensor(z)).numpy()
    error=np.abs(prediction-labels)*stats.span/2*1000
    return {'coordinate_mae_mm':float(error.mean()),'max_coordinate_error_mm':float(error.max()),'scope':'source-window fit only'}

def train(cfg,run,seed,arm,**kwargs):
    original=matched.progress
    matched.progress=lambda path,stage,**details:progress(path,'N18 matched ordinary continuation',**details)
    try:result=matched.train(cfg,run,seed,arm,**kwargs)
    finally:matched.progress=original
    if 'late_pool' in kwargs:z=kwargs['late_pool']['z'];labels=kwargs['late_pool']['labels']
    else:
        with np.load(Path(run).parent.parent/'features/FEATURES.npz',allow_pickle=False) as d:z=d['z'];labels=d['labels']
    source,_=baseline.load_checkpoint(cfg['initial'][str(seed)]['run']);endpoint,_=baseline.load_checkpoint(run)
    result.update(source_fit=fit_mm(cfg,source,z,labels),endpoint_fit=fit_mm(cfg,endpoint,z,labels))
    common.write_json(Path(run)/'RESULT.json',result);return result

def evaluate(cfg,run,*,backend_factory=None,server_factory=None,trajectory=None,stop_after=None):
    from spatial.backend import RealBackend
    run=Path(run);root=run.parent;budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=None;rows=[]
    entry=cfg['selection'][0];source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
    try:
        for model in cfg['models']:
            budget.tick();saved=common.episode_unit(run,'evaluation',model)
            if saved:
                row,a=saved
                if row['late_state_sha256']!=entry['late_state_sha256'] or not lane_provenance.reconcile(a)['matches'] or not np.array_equal(a['action_xy'][:600],source['action_xy'][:600]):raise ValueError('N18 committed paired action/state drift')
            else:
                if backend is None:backend=(backend_factory or RealBackend)('cuda')
                endpoint_run=root/'training'/model;receipt=common.read_json(endpoint_run/'RESULT.json')
                if receipt['contract_digest']!=cfg['digest'] or receipt['updates']!=cfg['train']['updates']:raise ValueError('N18 endpoint contract/update mismatch')
                inner=(server_factory or (lambda _:SeededServer(cfg,endpoint_run,'cuda')))(model);late={}
                try:
                    server=ReplayThen(cfg,source,'student',inner,run)
                    def callback(event):
                        budget.tick();step=event['step'];progress(run,'N18 known-state H6 closed loop',episodes_done=len(rows),episodes_planned=len(cfg['models']),model=model,episode_step=step)
                        if step<=cfg['prefix_steps']:
                            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                                if not np.allclose(event['truth'][field],source[field][step],atol=cfg['prefix_tolerance'],rtol=0):raise ValueError('N18 source prefix dynamics mismatch')
                        if step==cfg['prefix_steps']:
                            sha,physical=physical_initial_state(backend)
                            hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']]
                            if sha!=entry['late_state_sha256'] or hashes!=entry['late_camera_sha256']:raise ValueError('N18 known source state/camera mismatch')
                            late.update(sha=sha,hashes=hashes,physical=physical)
                    callback,capture=lane_provenance.instrument(callback)
                    row,a=(trajectory or rollout.trajectory)(ResetGuard(backend,entry['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                        inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                    if not late or not row['valid']:raise ValueError('N18 known state not reached/invalid')
                    a,proof=lane_provenance.finalize(capture,a);a.update({'late_physical__'+k:v for k,v in late['physical'].items()})
                    row.update(model=model,late_state_sha256=late['sha'],late_camera_sha256=late['hashes'],initial_state_sha256=entry['initial_state_sha256'],camera_receipts=server.receipts,camera_health_all_valid=True,provenance=proof)
                    common.episode_unit(run,'evaluation',model,row=row,arrays=a)
                finally:
                    if inner.teacher._server.backend is not None:bound_release(inner.teacher._server.backend);inner.teacher._server.backend=None
            rows.append(row);progress(run,'N18 known-state H6 closed loop',episodes_done=len(rows),episodes_planned=len(cfg['models']));budget.tick()
            if stop_after is not None and len(rows)==stop_after:raise Paused('isolated known-state commit pause')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),'episodes':len(rows),'teacher_action_queries':0,'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
