from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import camera_stats,bound_release
from research import lane_provenance
from research.p1_closeout.runtime import Budget,Paused,progress
from . import config

def reserve_query(run,cfg):
    run=Path(run);path=run/'teacher_query_ledger.json';ledger=common.read_json(path) if path.exists() else {'attempted_calls':0,'cap_calls':cfg['max_teacher_calls']}
    if ledger['cap_calls']!=cfg['max_teacher_calls']:raise ValueError('N12 query cap drift')
    if ledger['attempted_calls']>=ledger['cap_calls']:
        common.write_json(run/'BUDGET_EXHAUSTED.json',{'reason':'frozen teacher query cap reached','ledger':ledger});raise Paused('teacher query budget exhausted')
    ledger['attempted_calls']+=1;common.write_json(path,ledger);return ledger

class GuardedTeacher:
    def __init__(self,run,cfg):self.run=Path(run);self.cfg=cfg;self.inner=rollout.TeacherSixServer('cuda');self.observations=[]
    def begin_episode(self):self.observations=[]
    def chunk(self,window):
        frames=[{key:camera_stats(frame[key],self.cfg['camera_health']) for key in ('cam_top','cam_side')} for frame in window]
        if not all(s['healthy'] for f in frames for s in f.values()):raise ValueError('N12 camera health failure')
        reserve_query(self.run,self.cfg);value=self.inner.chunk(window);self.observations.append(frames);return value
    def synchronize(self):self.inner.synchronize()
    def close(self):
        backend=self.inner.server.backend
        if backend is not None:bound_release(backend);self.inner.server.backend=None

def execute(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();backend=RealBackend('cuda');teacher=None;rows=[]
    try:
        for chosen in cfg['selection']:
            budget.tick();entry=chosen['reset'];key=f'teacher|{entry["seed"]}'
            saved=common.episode_unit(run,'evaluation',key)
            if saved:
                row,arrays=saved
                if row['initial_state_sha256']!=entry['initial_state_sha256'] or not row['camera_health_all_valid'] or not lane_provenance.reconcile(arrays)['matches']:raise ValueError('N12 committed evidence drift')
                rows.append(row);continue
            if teacher is None:teacher=GuardedTeacher(run,cfg)
            teacher.begin_episode();guard=ResetGuard(backend,entry['initial_state_sha256'])
            def callback(event):
                budget.tick();progress(run,'N12 teacher reachability',episodes_done=len(rows),episodes_planned=6,seed=entry['seed'],episode_step=event['step'],diagnostic_phase=chosen['diagnostic_phase'])
            callback,capture=lane_provenance.instrument(callback)
            row,arrays=rollout.trajectory(guard,teacher,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False,on_replan=callback)
            arrays,proof=lane_provenance.finalize(capture,arrays)
            if not row['valid']:raise ValueError('N12 invalid physical reset')
            row.update(model='teacher',initial_state_sha256=entry['initial_state_sha256'],diagnostic_phase=chosen['diagnostic_phase'],source_student_failures=chosen['source_failures'],
                camera_health_all_valid=True,camera_receipts=teacher.observations,teacher_calls=row['generations'],provenance=proof)
            common.episode_unit(run,'evaluation',key,row=row,arrays=arrays);rows.append(row)
            progress(run,'N12 teacher reachability',episodes_done=len(rows),episodes_planned=6,seed=entry['seed'])
        budget.tick();ledger=common.read_json(run/'teacher_query_ledger.json')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),'episodes':len(rows),
            'teacher_query_ledger':ledger,'training_updates':0,'new_states':0,'scope':cfg['scope']};common.write_json(run/'RESULT.json',result);return result
    finally:
        if teacher is not None:teacher.close()
        bound_release(backend)
