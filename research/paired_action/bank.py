"""Capture before executing the cut chunk, including terminal partial archives."""
import numpy as np
from research.skill_recovery import common,rollout
from research.banked_rotation.runner import verify_prefix,CutCaptured
from research.rotation_reference.runner import query_data,arrays_digest
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.coupled_transfer.runner import WorkBudget
from research.angular_supervision.runtime import progress


def bank(cfg,run):
    from spatial.backend import RealBackend
    budget=WorkBudget(run,cfg['caps_hours']['bank']);backend=None;units=[]
    try:
        for cell in cfg['cells']:
            budget.tick();saved=common.episode_unit(run,'bank',cell['id'])
            if saved:units.append(saved[0]);continue
            if backend is None:backend=RealBackend('cuda:0')
            src=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
            guard=ResetGuard(backend,cell['initial_state_sha256'])
            class Saved:
                calls=0
                def synchronize(self):pass
                def chunk(self,window):
                    step=self.calls*6;self.calls+=1;budget.tick();verify_prefix(cfg,backend,window,src,step)
                    # trajectory validates shape before on_replan. At the cut,
                    # the callback commits and raises before any queued action.
                    if step==cell['cut_step']:return np.zeros((6,2),dtype=np.float32)
                    if step>cell['cut_step']:raise ValueError('capture crossed cut')
                    return src['action_xy'][step:step+6].copy()
            def callback(e):
                budget.tick();progress(run,'paired genuine input bank',cell_id=cell['id'],episode_step=e['step'])
                if e['step']!=cell['cut_step']:return
                raw=query_data(e['window']);sha,physical=physical_initial_state(backend)
                cameras=[{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in e['window']]
                if not all(v['healthy'] for f in cameras for v in f.values()):raise ValueError('bank camera unhealthy')
                hashes=[{c:v['sha256'] for c,v in f.items()} for f in cameras]
                row={'cell_id':cell['id'],'cut_step':cell['cut_step'],'physical_sha256':sha,'input_sha256':arrays_digest(raw),
                    'camera_sha256':hashes,'camera_health':cameras,'historical_camera_sha256':cell['expected_camera_sha256'],
                    'historical_pixels_match':hashes==cell['expected_camera_sha256'],'source_initial_sha256':guard.fingerprint,
                    'policy_queries':0,'teacher_action_queries':0}
                data={**raw,**{'physical__'+k:v for k,v in physical.items()},**{'initial_physical__'+k:v for k,v in guard.initial.items()}}
                common.episode_unit(run,'bank',cell['id'],row=row,arrays=data);units.append(row);raise CutCaptured()
            try:
                rollout.trajectory(guard,Saved(),condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
                    inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+6,on_replan=callback)
            except CutCaptured:pass
            else:raise ValueError('bank cut not captured')
        common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'units':units,'policy_queries':0,'teacher_action_queries':0})
    finally:
        if backend is not None:bound_release(backend)
        budget.account()
