"""Bounded, zero-query replay comparison with/without a live auxiliary renderer."""
import numpy as np
from research.skill_recovery import common,rollout
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.p1_closeout.runtime import Budget
from research.rotation_reference import config

def main():
    from spatial.backend import RealBackend
    cfg=config.build();cell=cfg['cells'][0]
    root=common.ROOT/'.runtime/n25_camera_probe_20261012'
    if (root/'RESULT.json').exists():raise ValueError('completed camera diagnostic retained')
    results=[]
    for auxiliary_live in (False,True):
        run=root/('auxiliary_live' if auxiliary_live else 'primary_only');budget=Budget(run,1/60)
        source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        primary=auxiliary=None;cut=cell['cut_step'];observation_window=None
        try:
            with common.worker_session(run,stage='N25 zero-query camera diagnostic',device='cuda'):
                budget.tick();primary=RealBackend('cuda')
                if auxiliary_live:auxiliary=RealBackend('cuda')
                expected=cell['expected_camera_sha256'];errors={}
                class Saved:
                    calls=0
                    def chunk(self,window):
                        step=self.calls*6;self.calls+=1
                        return source['action_xy'][step:step+6].copy()
                    def synchronize(self):pass
                def callback(event):
                    budget.tick();step=event['step']
                    for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                        delta=np.asarray(event['truth'][field])-source[field][step]
                        errors[field]=max(errors.get(field,0.),float(np.max(np.abs(delta))))
                row,a=rollout.trajectory(ResetGuard(primary,cell['initial_state_sha256']),Saved(),
                    condition=common.condition_for_cell('home'),reset_seed=cell['seed'],inference_seed=1000000+cell['seed'],
                    mode='h6',horizon=6,executed_length=6,max_steps=cut,record_images=False,on_replan=callback)
                # Last observation history contains step47/48; exact raw source windows are not archived.
                obs=primary.env.get_observation()
                current={c:camera_stats(obs[c],cfg['camera_health']) for c in ('cam_top','cam_side')}
                sha,physics=physical_initial_state(primary)
                final_errors={k:float(np.max(np.abs(np.asarray(primary.truth(obs)[k])-source[k][cut])))
                    for k in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state')}
                result={'auxiliary_live':auxiliary_live,'prefix_steps':cut,'step48_camera':current,
                    'expected_step48_camera':expected[-1],'matches_historical_final_pixels':{c:current[c]['sha256']==expected[-1][c] for c in current},
                    'prefix_replan_max_abs_dynamics_error':errors,'final_max_abs_dynamics_error':final_errors,
                    'full_physical_sha256':sha,'teacher_action_queries':0}
                common.atomic_npz(run/'CUT.npz',**{c:obs[c] for c in current},**{'physical__'+k:v for k,v in physics.items()})
                budget.tick();common.write_json(run/'RESULT.json',result);results.append(result)
        finally:
            if auxiliary is not None:bound_release(auxiliary)
            if primary is not None:bound_release(primary)
    report={'status':'COMPLETE_ZERO_QUERY_DIAGNOSTIC','results':results,'scope':'bounded48-step replay and auxiliary renderer comparison; original RGB unavailable, only hashes can be compared'}
    common.write_json(root/'RESULT.json',report);common.write_json(common.ROOT/'reports/rotation_reference_20261012/CAMERA_PROBE.json',report)
    print(report)

if __name__=='__main__':main()
