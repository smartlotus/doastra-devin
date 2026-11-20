from pathlib import Path
from copy import deepcopy
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.late_reachability.evaluate import ReplayThen
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import bound_release,camera_stats
from research import lane_provenance
from research.p1_closeout.runtime import Budget,Paused,progress
from . import config

def execute(cfg,run,*,stop_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=None;rows=[]
    entry=cfg['selection'][0];source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
    try:
        for model in cfg['models']:
            budget.tick();saved=common.episode_unit(run,'evaluation',model)
            if model.startswith('control_'):
                endpoint=Path(cfg['retained_controls'][model]['run']);serving=deepcopy(cfg);serving['train']['updates']=200
            else:endpoint=run.parent/'training'/model;serving=cfg
            pointer=common.read_json(endpoint/'CHECKPOINT.json')['current']
            if saved:
                row,a=saved
                if row['endpoint_sha256']!=pointer['sha256'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('committed identity/action mismatch')
            else:
                if backend is None:backend=RealBackend('cuda')
                inner=SeededServer(serving,endpoint,'cuda')
                try:
                    server=ReplayThen(cfg,source,'student',inner,run);late={}
                    def callback(event):
                        budget.tick();step=event['step'];progress(run,'N23 matched H6 evaluation',model=model,episode_step=step,episodes_done=len(rows),episodes_planned=len(cfg['models']))
                        if step<=600:
                            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                                if not np.allclose(event['truth'][field],source[field][step],atol=1e-8,rtol=0):raise ValueError('prefix dynamics mismatch: '+field)
                        if step==600:
                            sha,physical=physical_initial_state(backend)
                            hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']]
                            if sha!=entry['late_state_sha256'] or hashes!=entry['late_camera_sha256']:raise ValueError('paired boundary mismatch')
                            late.update(sha=sha,physical=physical,hashes=hashes)
                    callback,capture=lane_provenance.instrument(callback)
                    row,a=rollout.trajectory(ResetGuard(backend,entry['initial_state_sha256']),server,
                        condition=common.condition_for_cell('home'),reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],
                        mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                    if not late or not row['valid']:raise ValueError('late boundary not reached')
                    a,proof=lane_provenance.finalize(capture,a)
                    a.update({'late_physical__'+k:v for k,v in late['physical'].items()})
                    row.update(model=model,endpoint_sha256=pointer['sha256'],late_state_sha256=late['sha'],
                        late_camera_sha256=late['hashes'],camera_health_all_valid=True,camera_receipts=server.receipts,provenance=proof)
                    common.episode_unit(run,'evaluation',model,row=row,arrays=a)
                finally:
                    aux=inner.teacher._server.backend
                    if aux is not None:bound_release(aux);inner.teacher._server.backend=None
            rows.append(row);budget.tick();progress(run,'N23 matched H6 evaluation',episodes_done=len(rows),episodes_planned=len(cfg['models']))
            if stop_after is not None and len(rows)==stop_after:raise Paused('N23 native episode commit boundary')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),'episodes':len(rows),'teacher_action_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
