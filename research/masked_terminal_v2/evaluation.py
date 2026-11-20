from pathlib import Path
from research.late_reachability import evaluate as late
from research.baseline_stability.compute import SeededServer
from research.skill_recovery import common
from research import lane_provenance
import numpy as np
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.fte_followup.recovery_validation import ResetGuard
from research.p1_closeout.runtime import Budget,progress
from . import config

def evaluate(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=RealBackend('cuda');rows=[];source=common.episode_unit(cfg['selection'][0]['source_run'],'relabel',cfg['selection'][0]['source_key'])[1]
    try:
        for model in cfg['models']:
            path=run.parent/'training'/model;rowsaved=common.episode_unit(run,'evaluation',model)
            if rowsaved:row,a=rowsaved;rows.append(row);continue
            inner=SeededServer(cfg,path,'cuda');server=late.ReplayThen(cfg,source,'student',inner,run);lateinfo={}
            def callback(event):
                budget.tick();step=event['step'];progress(run,'N20 repair known-state evaluation',model=model,episode_step=step)
                if step==cfg['prefix_steps']:
                    sha,physical=late.physical_initial_state(backend);hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']];lateinfo.update(sha=sha,hashes=hashes,physical=physical)
            callback,capture=lane_provenance.instrument(callback);row,a=late.rollout.trajectory(ResetGuard(backend,cfg['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=cfg['seed'],inference_seed=1000000+cfg['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
            a,proof=lane_provenance.finalize(capture,a);row.update(model=model,valid=True,late_state_sha256=lateinfo['sha'],late_camera_sha256=lateinfo['hashes'],camera_health_all_valid=True,provenance=proof);common.episode_unit(run,'evaluation',model,row=row,arrays=a);rows.append(row)
            if inner.teacher._server.backend is not None:bound_release(inner.teacher._server.backend);inner.teacher._server.backend=None
            inner.close();budget.tick()
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),'teacher_action_queries':0};common.write_json(run/'RESULT.json',result);return result
    finally:bound_release(backend)

