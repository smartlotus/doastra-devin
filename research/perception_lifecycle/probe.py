import hashlib,time
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.fte_followup.recovery_validation import physical_initial_state
from research.p1_closeout.runtime import Budget,progress

def bound_release(backend):
    """Release ONLY the owned MjrContext while its own GL context is still current.

    No installed-library bytes or scientific state are changed. The native backend
    then releases its GL window with MjrContext already cleared, avoiding double free.
    """
    renderer=backend.env.renderer
    if renderer is not None and getattr(renderer,'_mjr_context',None) is not None:
        context=getattr(renderer,'_gl_context',None)
        if context is None:raise ValueError('no owned GL context available for bound release')
        context.make_current();renderer._mjr_context.free();renderer._mjr_context=None
    backend.close()

def camera_stats(image,threshold):
    a=np.asarray(image)
    if a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8:raise ValueError('expected RGB uint8 camera')
    std=float(a.std());zero=float((a==0).mean())
    return {'sha256':hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),'mean':float(a.mean()),'std':std,
            'zero_fraction':zero,'healthy':std>=threshold['min_std_uint8'] and zero<=threshold['max_zero_fraction']}

def execute(cfg,run,arm):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_per_arm_hours']);budget.tick()
    primary=auxiliary=None;rows=[];attempt=run/'attempts'/str(time.time_ns());attempt.mkdir(parents=True,exist_ok=True)
    try:
        primary=RealBackend('cuda')
        for phase in cfg['phases']:
            budget.tick()
            if phase=='auxiliary_live':auxiliary=RealBackend('cuda')
            if phase=='auxiliary_closed':
                if arm=='bound_release':bound_release(auxiliary)
                else:auxiliary.close()
                auxiliary=None
            for entry in cfg['resets']:
                budget.tick();obs=primary.reset(common.condition_for_cell('home'),entry['seed'])
                fingerprint,physical=physical_initial_state(primary)
                if fingerprint!=entry['initial_state_sha256']:raise ValueError('N9 physical reset drift')
                cameras={key:camera_stats(obs[key],cfg['camera_health']) for key in ('cam_top','cam_side')}
                row={'arm':arm,'phase':phase,'reset_seed':entry['seed'],'physical_sha256':fingerprint,
                     'cameras':cameras,'healthy':all(v['healthy'] for v in cameras.values())}
                common.episode_unit(attempt,'observations',f'{phase}|{entry["seed"]}',row=row,
                    arrays={key:obs[key] for key in ('cam_top','cam_side')}|{'initial_'+k:v for k,v in physical.items()})
                rows.append(row);progress(run,arm,phase=phase,reset_seed=entry['seed'],observations_done=len(rows),observations_planned=9)
        budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'arm':arm,'rows':rows,
             'attempt':str(attempt),'policy_actions':0,'teacher_action_queries':0,'training_updates':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if auxiliary is not None:bound_release(auxiliary)
        if primary is not None:bound_release(primary)
