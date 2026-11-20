from pathlib import Path
import hashlib,sys
import numpy as np
from research.skill_recovery import common,rollout
from research.rotation_reference.runner import arrays_digest,query_data,seed_for
from research.teacher_reachability.evaluate import reserve_query
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.p1_closeout.runtime import Budget,Paused,progress
from research import lane_provenance
from . import config

class CutCaptured(Exception):pass

def source_arrays(cell):return common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]

def verify_prefix(cfg,backend,window,source,step):
    truth=backend.truth(window[-1])
    for k in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
        if not np.allclose(truth[k],source[k][step],atol=cfg['prefix_tolerance'],rtol=0):raise ValueError('source prefix dynamics mismatch: '+k)

def bank(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['caps_hours']['bank']);budget.tick();backend=None;units=[]
    try:
        for cell in cfg['cells']:
            saved=common.episode_unit(run,'bank',cell['id'])
            if saved:units.append(saved[0]);continue
            if backend is None:backend=RealBackend('cuda')
            source=source_arrays(cell)
            class Saved:
                calls=0
                def chunk(self,w):
                    step=self.calls*6;self.calls+=1;budget.tick();verify_prefix(cfg,backend,w,source,step)
                    return source['action_xy'][step:step+6].copy()
                def synchronize(self):pass
            def callback(event):
                budget.tick();step=event['step']
                progress(run,'N26 zero-query input bank',samples_done=len(units),samples_planned=len(cfg['cells']),cell=cell['id'],episode_step=step)
                if step==cell['cut_step']:
                    raw=query_data(event['window']);sha,physical=physical_initial_state(backend)
                    hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']]
                    row={'cell_id':cell['id'],'cut_step':step,'physical_sha256':sha,'input_sha256':arrays_digest(raw),
                        'camera_sha256':hashes,'historical_camera_sha256':cell['expected_camera_sha256'],'historical_pixels_match':hashes==cell['expected_camera_sha256'],
                        'source_initial_sha256':cell['initial_state_sha256'],'policy_queries':0}
                    common.episode_unit(run,'bank',cell['id'],row=row,arrays={**raw,**{'physical__'+k:v for k,v in physical.items()}})
                    units.append(row);raise CutCaptured()
            try:rollout.trajectory(ResetGuard(backend,cell['initial_state_sha256']),Saved(),condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
                inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+6,record_images=False,on_replan=callback)
            except CutCaptured:pass
            else:raise ValueError('bank cut not captured')
        budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'units':units,'policy_queries':0,'teacher_action_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)

def private_window(template,data):
    return [dict(f,cam_top=data['cam_top'][i].copy(),cam_side=data['cam_side'][i].copy(),
        **{k:float(data['joint_state'][i,j]) for j,k in enumerate(common.STATE_NAMES)}) for i,f in enumerate(template)]

class PairServer:
    def __init__(self,cfg,run,cell,arm,source,backend,budget,bank_unit,get_teacher,get_student,request_stop=None):
        self.cfg,self.run,self.cell,self.arm,self.source,self.backend,self.budget=cfg,Path(run),cell,arm,source,backend,budget
        self.bank_row,self.bank_data=bank_unit;self.get_teacher,self.get_student=get_teacher,get_student
        self.calls=0;self.queries=[];self.receipts=[];self.cut=None;self.request_stop=request_stop;self.first_input_sha=None
    def synchronize(self):pass
    def chunk(self,window):
        self.budget.tick();step=self.calls*6;self.calls+=1;cut=self.cell['cut_step']
        receipt=[{c:camera_stats(f[c],self.cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window]
        if not all(v['healthy'] for f in receipt for v in f.values()):raise ValueError('live camera unhealthy')
        self.receipts.append(receipt)
        if step<=cut:verify_prefix(self.cfg,self.backend,window,self.source,step)
        if step<cut:return self.source['action_xy'][step:step+6].copy()
        live=query_data(window);sha,physical=physical_initial_state(self.backend)
        if step==cut:
            if sha!=self.bank_row['physical_sha256']:raise ValueError('live cut full physical state differs from bank')
            actual={k:self.bank_data[k] for k in ('cam_top','cam_side','joint_state')}
            if arrays_digest(actual)!=self.bank_row['input_sha256'] or not np.array_equal(actual['joint_state'],live['joint_state']):raise ValueError('bank input checksum/joint mismatch')
            self.first_input_sha=arrays_digest(actual);self.cut={'sha':sha,'physical':physical}
        else:actual=live
        if self.arm=='student':return self.get_student().chunk(private_window(window,actual))
        key=f"{self.cell['id']}|teacher|{step}";saved=common.episode_unit(self.run,'teacher_queries',key)
        if saved:
            q,data=saved
            archived={k:data[k] for k in ('cam_top','cam_side','joint_state')}
            if q['physical_sha256']!=sha or not np.array_equal(archived['joint_state'],live['joint_state']) or arrays_digest(archived)!=q['input_sha256']:raise ValueError('cached teacher state/joint/archive identity mismatch')
            if q['teacher_seed']!=seed_for(self.cfg,self.cell,step) or q['cell_id']!=self.cell['id'] or q['step']!=step or q['nfe']!=100 or q['scheduler']!='DDPMScheduler' or data['teacher_raw_chunk'].shape!=(16,2) or not np.array_equal(data['label'],data['teacher_raw_chunk'][1:7]):raise ValueError('cached sampling/raw identity mismatch')
            if step==cut and arrays_digest(archived)!=self.bank_row['input_sha256']:raise ValueError('first cached input differs from registered bank')
            raw=data['teacher_raw_chunk'];replay=True
        else:
            teacher=self.get_teacher();self.budget.tick();attempt=reserve_query(self.run,self.cfg)['attempted_calls']
            q={'cell_id':self.cell['id'],'step':step,'attempt':attempt,'teacher_seed':seed_for(self.cfg,self.cell,step),
                'physical_sha256':sha,'input_sha256':arrays_digest(actual),'input_source':'registered_cut_bank' if step==cut else 'genuine_live_window'}
            common.write_json(self.run/'attempts'/f'attempt_{attempt:04d}.json',q)
            raw=np.asarray(teacher.server.chunk(private_window(window,actual),q['teacher_seed']),dtype=np.float32)
            scheduler=teacher.server.policy.diffusion.noise_scheduler
            if raw.shape!=(16,2) or not np.isfinite(raw).all() or scheduler.__class__.__name__!='DDPMScheduler' or len(scheduler.timesteps)!=100:raise ValueError('original DDPM100 raw output invalid')
            q.update(scheduler='DDPMScheduler',nfe=100)
            data={**actual,'teacher_raw_chunk':raw,'label':raw[1:7].copy(),**{'physical__'+k:v for k,v in physical.items()}}
            common.episode_unit(self.run,'teacher_queries',key,row=q,arrays=data);archived=actual;replay=False
        stem=hashlib.sha256(key.encode()).hexdigest();file=f'units/teacher_queries/{stem}.npz'
        self.queries.append({**q,'key':key,'file':file,'sha256':common.sha256_file(self.run/file),
            'archived_query_replayed':replay,'live_render_input_matches_archive':arrays_digest(live)==arrays_digest(archived)})
        if self.request_stop==len(self.queries):(self.run/'STOP').write_text('engineering committed-query STOP\n',encoding='utf-8')
        self.budget.tick();return raw[1:7].copy()

def evaluate(cfg,run,*,request_stop_after_query=None):
    from spatial.backend import RealBackend
    run=Path(run)
    if request_stop_after_query is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('engineering injection only')
    budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=None;teacher=None;rows=[]
    def get_teacher():
        nonlocal teacher
        if teacher is None:teacher=rollout.TeacherSixServer('cuda')
        return teacher
    try:
        for index,cell in enumerate(cfg['cells']):
            for arm in (cfg['arms'] if index%2==0 else list(reversed(cfg['arms']))):
                budget.tick();key=cell['id']+'|'+arm;saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,a=saved
                    if not lane_provenance.reconcile(a)['matches']:raise ValueError('committed trajectory action drift')
                else:
                    if backend is None:backend=RealBackend('cuda')
                    source=source_arrays(cell);student=None
                    def get_student():
                        nonlocal student
                        if student is None:student=SeededServer(cfg,cfg['endpoints'][cell['model']]['run'],'cuda')
                        return student
                    try:
                        bank_unit=common.episode_unit(run.parent/'bank','bank',cell['id'])
                        server=PairServer(cfg,run,cell,arm,source,backend,budget,bank_unit,get_teacher,get_student,request_stop_after_query)
                        def callback(e):budget.tick();progress(run,'N26 paired banked reference',episodes_done=len(rows),episodes_planned=cfg['episodes'],cell=cell['id'],arm=arm,episode_step=e['step'])
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(ResetGuard(backend,cell['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
                            inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+cfg['continuation_steps'],record_images=False,on_replan=callback)
                        if not server.cut or not row['valid']:raise ValueError('banked cut not reached')
                        a,proof=lane_provenance.finalize(capture,a);a.update({'cut_physical__'+k:v for k,v in server.cut['physical'].items()})
                        for q in server.queries:q['valid_lanes']=min(6,row['steps']-q['step'])
                        row.update(cell_id=cell['id'],arm=arm,cut_step=cell['cut_step'],reset_seed=cell['seed'],source_model=cell['model'],
                            cut_physical_sha256=server.cut['sha'],initial_state_sha256=cell['initial_state_sha256'],
                            first_policy_input_sha256=server.first_input_sha,queries=server.queries,camera_receipts=server.receipts,
                            camera_health_all_valid=True,provenance=proof,student_endpoint_sha256=cfg['endpoints'][cell['model']]['endpoint_sha256'])
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    finally:
                        if student is not None and student.teacher._server.backend is not None:bound_release(student.teacher._server.backend);student.teacher._server.backend=None
                rows.append(row);budget.tick();progress(run,'N26 paired banked reference',episodes_done=len(rows),episodes_planned=cfg['episodes'])
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,
            'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows),
            'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json'),'training_updates':0,'new_reset_states':0,'episodes':len(rows),'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        failed=sys.exc_info()[0] is not None
        try:
            if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend);teacher.server.backend=None
            if backend is not None:bound_release(backend)
        finally:
            try:budget.tick()
            except Paused:
                if not failed:raise
