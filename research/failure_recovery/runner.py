from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.banked_rotation.runner import PairServer,verify_prefix,CutCaptured
from research.rotation_reference.runner import query_data,arrays_digest
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.angular_supervision.runtime import progress,Paused
from research.coupled_transfer.runner import WorkBudget
from research import lane_provenance
from . import config

def source(cell):return common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]

def bank(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=WorkBudget(run,cfg['caps_hours']['bank']);backend=None;units=[]
    try:
        for cell in cfg['cells']:
            budget.tick();saved=common.episode_unit(run,'bank',cell['id'])
            if saved:units.append(saved[0]);continue
            if backend is None:backend=RealBackend('cuda')
            src=source(cell);guard=ResetGuard(backend,cell['initial_state_sha256'])
            class Saved:
                calls=0
                def synchronize(self):pass
                def chunk(self,window):
                    step=self.calls*6;self.calls+=1;budget.tick();verify_prefix(cfg,backend,window,src,step)
                    return src['action_xy'][step:step+6].copy()
            def callback(e):
                budget.tick();progress(run,'N32 genuine zero-query bank',samples_done=len(units),samples_planned=len(cfg['cells']),cell_id=cell['id'],episode_step=e['step'])
                if e['step']!=cell['cut_step']:return
                raw=query_data(e['window']);sha,physical=physical_initial_state(backend)
                cameras=[{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in e['window']]
                if not all(v['healthy'] for f in cameras for v in f.values()):raise ValueError('N32 bank camera unhealthy')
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
            else:raise ValueError('N32 cut bank not captured')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'units':units,'policy_queries':0,'teacher_action_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
        budget.account()

class CountedStudent:
    def __init__(self,inner,budget,cap):self.inner,self.budget,self.cap=inner,budget,cap
    def chunk(self,window):self.budget.charge('student_forwards',self.cap);return self.inner.chunk(window)
    def synchronize(self):self.inner.synchronize()
    def close(self):
        aux=self.inner.teacher._server.backend
        if aux is not None:bound_release(aux);self.inner.teacher._server.backend=None

def evaluate(cfg,run,*,teacher_factory=None,request_stop_after_query=None):
    from spatial.backend import RealBackend
    run=Path(run)
    if (teacher_factory is not None or request_stop_after_query is not None) and not run.is_relative_to(common.ROOT/'.runtime'):
        raise ValueError('N32 fixture/injection engineering only')
    budget=WorkBudget(run,cfg['caps_hours']['evaluation']);backend=None;teacher=None;rows=[]
    def get_teacher():
        nonlocal teacher
        if teacher is None:teacher=(teacher_factory or (lambda:rollout.TeacherSixServer('cuda')))()
        return teacher
    try:
        for index,cell in enumerate(cfg['cells']):
            for arm in (cfg['arms'] if index%2==0 else list(reversed(cfg['arms']))):
                budget.tick();key=cell['id']+'|'+arm;saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,a=saved
                    if not lane_provenance.reconcile(a)['matches'] or row['student_endpoint_sha256']!=cfg['endpoints'][cell['model']]['endpoint_sha256']:raise ValueError('committed N32 identity/actions changed')
                else:
                    if backend is None:backend=RealBackend('cuda')
                    src=source(cell);student=None
                    def get_student():
                        nonlocal student
                        if student is None:student=CountedStudent(SeededServer(cfg,cfg['endpoints'][cell['model']]['run'],'cuda'),budget,cfg['max_student_calls'])
                        return student
                    try:
                        b=common.episode_unit(run.parent/'bank','bank',cell['id'])
                        server=PairServer(cfg,run,cell,arm,src,backend,budget,b,get_teacher,get_student,request_stop_after_query)
                        guard=ResetGuard(backend,cell['initial_state_sha256'])
                        def callback(e):budget.tick();progress(run,'N32 paired real-failure reference',episodes_done=len(rows),episodes_planned=cfg['episodes'],cell_id=cell['id'],arm=arm,episode_step=e['step'])
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
                            inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+cfg['continuation_steps'],on_replan=callback)
                        if not server.cut or not row['valid']:raise ValueError('N32 bank cut not admitted')
                        a,proof=lane_provenance.finalize(capture,a)
                        a.update({'initial_physical__'+k:v for k,v in guard.initial.items()});a.update({'cut_physical__'+k:v for k,v in server.cut['physical'].items()})
                        for q in server.queries:q['valid_lanes']=min(6,row['steps']-q['step'])
                        row.update(cell_id=cell['id'],arm=arm,cut_step=cell['cut_step'],source_model=cell['model'],
                            initial_state_sha256=guard.fingerprint,cut_physical_sha256=server.cut['sha'],first_policy_input_sha256=server.first_input_sha,
                            camera_receipts=server.receipts,camera_health_all_valid=True,queries=server.queries,provenance=proof,
                            student_endpoint_sha256=cfg['endpoints'][cell['model']]['endpoint_sha256'])
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    finally:
                        if student is not None:student.close()
                rows.append(row);budget.tick();progress(run,'N32 paired real-failure reference',episodes_done=len(rows),episodes_planned=cfg['episodes'])
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'episodes':len(rows),
            'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows),
            'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json'),'training_updates':0,'new_reset_states':0,'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend);teacher.server.backend=None
        if backend is not None:bound_release(backend)
        budget.account()
