from pathlib import Path
from copy import deepcopy
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.p1_closeout.runtime import Budget
from research.rotation_reference import config

def main():
    from spatial.backend import RealBackend
    cfg=config.build();cell=cfg['cells'][1];run=common.ROOT/'.runtime/n25_source_context_probe_20261012'
    if (run/'RESULT.json').exists():raise ValueError('context probe already retained')
    source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
    endpoint=common.read_json(common.ROOT/'plans/20261012_terminal_development/CONTRACT.json')
    primary=warm=None;budget=Budget(run,1/30);captured={};forward_errors=[]
    try:
        with common.worker_session(run,stage='N25 bounded source-context reconstruction',device='cuda'):
            budget.tick();primary=RealBackend('cuda');warm=SeededServer(endpoint,endpoint['endpoints'][cell['model']]['run'],'cuda')
            class SavedWarm:
                calls=0
                def synchronize(self):warm.synchronize()
                def chunk(self,window):
                    step=self.calls*6;self.calls+=1;budget.tick()
                    if step==cell['cut_step']:
                        captured.update(actual=[{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window])
                    else:
                        private=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
                        predicted=warm.chunk(private)
                        index=int(np.flatnonzero(source['captured_replan_steps']==step)[0])
                        forward_errors.append(float(np.max(np.abs(predicted-source['captured_predicted_chunks'][index]))))
                    return source['action_xy'][step:step+6].copy()
            row,a=rollout.trajectory(ResetGuard(primary,cell['initial_state_sha256']),SavedWarm(),
                condition=common.condition_for_cell('home'),reset_seed=cell['seed'],inference_seed=1000000+cell['seed'],
                mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+6,record_images=False)
            hashes=[{c:v['sha256'] for c,v in f.items()} for f in captured['actual']]
            report={'status':'COMPLETE_ZERO_TEACHER_QUERY_PROBE','cell':cell['id'],'cut_step':cell['cut_step'],
                'actual':captured['actual'],'expected':cell['expected_camera_sha256'],'exact_camera_match':hashes==cell['expected_camera_sha256'],
                'discarded_student_forward_calls':len(forward_errors),'max_source_prediction_error':max(forward_errors),
                'teacher_action_queries':0,'source_actions_replayed_exactly':bool(np.array_equal(a['action_xy'][:600],source['action_xy'][:600]))}
            budget.tick();common.write_json(run/'RESULT.json',report);common.write_json(common.ROOT/'reports/rotation_reference_20261012/SOURCE_CONTEXT_PROBE.json',report)
            print(report)
    finally:
        if warm is not None and warm.teacher._server.backend is not None:bound_release(warm.teacher._server.backend);warm.teacher._server.backend=None
        if primary is not None:bound_release(primary)

if __name__=='__main__':main()
