from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.matched_execution_loss import config as n11
from research.teacher_reachability.evaluate import reserve_query
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research import lane_provenance
from research.p1_closeout.runtime import Budget,progress
from . import config

class ReplayThen:
    def __init__(self,cfg,source,arm,inner,run):self.cfg=cfg;self.source=source;self.arm=arm;self.inner=inner;self.run=Path(run);self.calls=0;self.receipts=[]
    def chunk(self,window):
        step=self.calls*6;self.calls+=1
        receipt=[{cam:camera_stats(frame[cam],self.cfg['camera_health']) for cam in ('cam_top','cam_side')} for frame in window]
        if not all(c['healthy'] for f in receipt for c in f.values()):raise ValueError('N14 unhealthy camera')
        self.receipts.append(receipt)
        if step<self.cfg['prefix_steps']:return self.source['action_xy'][step:step+6].copy()
        if self.arm=='teacher':reserve_query(self.run,self.cfg)
        private=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
        return self.inner.chunk(private)
    def synchronize(self):self.inner.synchronize()

def execute(cfg,run,*,backend_factory=None,providers=None,trajectory=None,stop_after=None):
    from spatial.backend import RealBackend
    from research.p1_closeout.runtime import Paused
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();rows=[];backend=None;student=teacher=None;late_pairs={}
    try:
        for index,entry in enumerate(cfg['selection']):
            source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
            for arm in (('student','teacher') if index%2==0 else ('teacher','student')):
                budget.tick();key=f'{entry["seed"]}|{arm}'
                saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,arrays=saved
                    if not lane_provenance.reconcile(arrays)['matches'] or not np.array_equal(arrays['action_xy'][:cfg['prefix_steps']],source['action_xy'][:cfg['prefix_steps']]):raise ValueError('N14 committed action drift')
                    rows.append(row);late_pairs[entry['seed']]=(row['late_state_sha256'],row['late_camera_sha256']);continue
                if backend is None:
                    backend=(backend_factory or RealBackend)('cuda')
                    if providers:student,teacher=providers()
                    else:student=SeededServer(n11.load(),Path(cfg['student_run']),'cuda');teacher=rollout.TeacherSixServer('cuda')
                server=ReplayThen(cfg,source,arm,student if arm=='student' else teacher,run);late={}
                def callback(event):
                    budget.tick();step=event['step'];truth=event['truth']
                    progress(run,'N14 paired late-state reachability',episodes_done=len(rows),episodes_planned=cfg['episodes'],seed=entry['seed'],arm=arm,episode_step=step)
                    if step<=cfg['prefix_steps']:
                        for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                            if not np.allclose(truth[field],source[field][step],atol=cfg['prefix_tolerance'],rtol=0):raise ValueError('N14 scripted prefix differs from saved dynamics: '+field)
                    if step==cfg['prefix_steps']:
                        fingerprint,physical=physical_initial_state(backend)
                        hashes=[{cam:camera_stats(f[cam],cfg['camera_health'])['sha256'] for cam in ('cam_top','cam_side')} for f in event['window']]
                        if entry['seed'] in late_pairs and late_pairs[entry['seed']]!=(fingerprint,hashes):raise ValueError('N14 paired live late state/camera mismatch')
                        late_pairs[entry['seed']]=(fingerprint,hashes);late.update(fingerprint=fingerprint,hashes=hashes,physical=physical)
                callback,capture=lane_provenance.instrument(callback)
                row,arrays=(trajectory or rollout.trajectory)(ResetGuard(backend,entry['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                    inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                if not late or not row['valid']:raise ValueError('N14 prefix failed before late boundary')
                arrays,proof=lane_provenance.finalize(capture,arrays)
                if not np.array_equal(arrays['action_xy'][:cfg['prefix_steps']],source['action_xy'][:cfg['prefix_steps']]):raise ValueError('N14 prefix action mutation')
                arrays.update({'late_physical__'+k:v for k,v in late['physical'].items()})
                row.update(arm=arm,initial_state_sha256=entry['initial_state_sha256'],late_state_sha256=late['fingerprint'],late_camera_sha256=late['hashes'],
                    prefix_steps=cfg['prefix_steps'],camera_receipts=server.receipts,camera_health_all_valid=True,provenance=proof)
                common.episode_unit(run,'evaluation',key,row=row,arrays=arrays);rows.append(row);budget.tick()
                if stop_after is not None and len(rows)>=stop_after:raise Paused('isolated native rehearsal safe boundary')
        budget.tick();ledger=common.read_json(run/'teacher_query_ledger.json')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),'episodes':len(rows),'teacher_query_ledger':ledger,'scope':cfg['scope'],'training_updates':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if teacher is not None:
            aux=teacher.server.backend
            if aux is not None:bound_release(aux);teacher.server.backend=None
        if student is not None:
            aux=student.teacher._server.backend
            if aux is not None:bound_release(aux);student.teacher._server.backend=None
        if backend is not None:bound_release(backend)
