from pathlib import Path
import hashlib
import sys
import numpy as np
from research.skill_recovery import common,rollout
from research.teacher_reachability.evaluate import reserve_query
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.p1_closeout.runtime import Budget,Paused,progress
from research import lane_provenance
from . import config

def seed_for(cfg,cell,step):
    text=f"{cfg['teacher_weights_sha256']}|{cell['seed']}|{cell['cut_step']}|{step}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**31-1)

def arrays_digest(arrays):
    h=hashlib.sha256()
    for name,v in sorted(arrays.items()):
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()

def query_data(window):
    return {**{c:np.stack([f[c] for f in window]).copy() for c in ('cam_top','cam_side')},
        'joint_state':np.asarray([[f[k] for k in common.STATE_NAMES] for f in window],dtype=np.float32)}

def query_cache(run,key,input_arrays,physical_sha):
    saved=common.episode_unit(run,'teacher_queries',key)
    if saved is None:return None
    row,a=saved
    if row['input_sha256']!=arrays_digest(input_arrays) or row['physical_sha256']!=physical_sha:
        raise ValueError('cached teacher query input/state does not match replay')
    for name in input_arrays:
        if not np.array_equal(input_arrays[name],a[name]):raise ValueError('cached raw input mismatch')
    if a['teacher_raw_chunk'].shape!=(16,2) or not np.array_equal(a['label'],a['teacher_raw_chunk'][1:7]):raise ValueError('cached raw16 serving slice mismatch')
    return row,a

class Collector:
    def __init__(self,cfg,run,cell,source,backend,budget,teacher_getter,*,prefix_only=False,request_stop_after_query=None):
        self.cfg,self.run,self.cell,self.source,self.backend,self.budget,self.get_teacher=cfg,Path(run),cell,source,backend,budget,teacher_getter
        self.prefix_only=prefix_only;self.request_stop_after_query=request_stop_after_query
        self.calls=0;self.queries=[];self.receipts=[];self.cut_state=None;self.reused=0
    def synchronize(self):pass
    def chunk(self,window):
        self.budget.tick();step=self.calls*6;self.calls+=1;cut=self.cell['cut_step']
        receipts=[{c:camera_stats(f[c],self.cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window]
        if not all(v['healthy'] for f in receipts for v in f.values()):raise ValueError('N25 camera health failure')
        self.receipts.append(receipts)
        if step<=cut:
            truth=self.backend.truth(window[-1])
            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                if not np.allclose(truth[field],self.source[field][step],atol=self.cfg['prefix_tolerance'],rtol=0):raise ValueError('N25 prefix mismatch before teacher query: '+field)
        if step==cut:
            hashes=[{c:v['sha256'] for c,v in f.items()} for f in receipts]
            if hashes!=self.cell['expected_camera_sha256']:
                if self.run.is_relative_to(common.ROOT/'.runtime'):
                    import time
                    tag=str(time.time_ns());path=self.run/'diagnostics'/tag
                    common.atomic_npz(path.with_suffix('.npz'),**query_data(window))
                    common.write_json(path.with_suffix('.json'),{'cell_id':self.cell['id'],'step':step,'actual':receipts,
                        'expected_hashes':self.cell['expected_camera_sha256'],'teacher_action_queries':0,
                        'actual_input_file':str(path.with_suffix('.npz'))})
                raise ValueError('N25 cut input mismatch before teacher query')
            sha,physical=physical_initial_state(self.backend);self.cut_state={'sha':sha,'physical':physical,'cameras':hashes}
            if self.prefix_only:
                common.write_json(self.run/'PREFIX_ACCEPTANCE.json',{'status':'PASS','cell':self.cell['id'],'cut_step':cut,'physical_sha256':sha,'camera_sha256':hashes,'teacher_action_queries':0})
                raise Paused('engineering-only exact prefix admitted before query')
        if step<cut:return self.source['action_xy'][step:step+6].copy()
        raw_input=query_data(window);physical_sha,physical=physical_initial_state(self.backend)
        key=f"{self.cell['id']}|{step}";cached=query_cache(self.run,key,raw_input,physical_sha)
        if cached:
            q,a=cached;raw=a['teacher_raw_chunk'];self.reused+=1
            if q['teacher_seed']!=seed_for(self.cfg,self.cell,step) or q['cell_id']!=self.cell['id'] or q['step']!=step or q['scheduler']!=self.cfg['teacher_scheduler'] or q['nfe']!=100:raise ValueError('cached teacher sampling identity mismatch')
        else:
            teacher=self.get_teacher();self.budget.tick()
            attempt=reserve_query(self.run,self.cfg)['attempted_calls'];seed=seed_for(self.cfg,self.cell,step)
            q={'cell_id':self.cell['id'],'step':step,'attempt':attempt,'teacher_seed':seed,
                'input_sha256':arrays_digest(raw_input),'physical_sha256':physical_sha,'camera_sha256':[{c:v['sha256'] for c,v in f.items()} for f in receipts]}
            common.write_json(self.run/'attempts'/f'attempt_{attempt:04d}.json',q)
            private=[dict(f,cam_top=raw_input['cam_top'][i].copy(),cam_side=raw_input['cam_side'][i].copy(),
                **{k:float(raw_input['joint_state'][i,j]) for j,k in enumerate(common.STATE_NAMES)}) for i,f in enumerate(window)]
            raw=np.asarray(teacher.server.chunk(private,seed),dtype=np.float32)
            if raw.shape!=(16,2) or not np.isfinite(raw).all():raise ValueError('teacher raw16 invalid')
            scheduler=teacher.server.policy.diffusion.noise_scheduler
            q.update(scheduler=scheduler.__class__.__name__,nfe=len(scheduler.timesteps))
            if q['scheduler']!=self.cfg['teacher_scheduler'] or q['nfe']!=100:raise ValueError('teacher is not frozen DDPM100')
            a={**raw_input,'teacher_raw_chunk':raw,'label':raw[1:7].copy(),**{'physical__'+k:v for k,v in physical.items()}}
            common.episode_unit(self.run,'teacher_queries',key,row=q,arrays=a)
        stem=hashlib.sha256(key.encode()).hexdigest();file=f'units/teacher_queries/{stem}.npz'
        self.queries.append({**q,'key':key,'file':file,'sha256':common.sha256_file(self.run/file)})
        progress(self.run,'N25 bounded reference',cell=self.cell['id'],episode_step=step,teacher_queries=len(self.queries),cached_queries_reused=self.reused)
        if self.request_stop_after_query==len(self.queries):(self.run/'STOP').write_text('engineering-only STOP after committed query\n',encoding='utf-8')
        self.budget.tick();return raw[1:7].copy()

def execute(cfg,run,*,prefix_only=False,request_stop_after_query=None):
    from spatial.backend import RealBackend
    run=Path(run)
    if (prefix_only or request_stop_after_query is not None) and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('fault/preview injection only in isolated engineering run')
    if cfg.get('engineering_only') and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('engineering mode cannot target a formal run')
    budget=Budget(run,cfg['cap_hours']);budget.tick();backend=None;teacher=None;rows=[]
    def get_teacher():
        nonlocal teacher
        if teacher is None:teacher=rollout.TeacherSixServer('cuda')
        return teacher
    try:
        for cell in cfg['cells']:
            budget.tick();saved=common.episode_unit(run,'collection',cell['id'])
            if saved:
                row,a=saved
                if not lane_provenance.reconcile(a)['matches']:raise ValueError('saved N25 trajectory drift')
            else:
                if backend is None:backend=RealBackend('cuda')
                source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
                if hashlib.sha256(np.ascontiguousarray(source['action_xy'][:cell['cut_step']]).tobytes()).hexdigest()!=cell['source_prefix_action_sha256']:raise ValueError('frozen source prefix changed')
                server=Collector(cfg,run,cell,source,backend,budget,get_teacher,prefix_only=prefix_only,request_stop_after_query=request_stop_after_query)
                def callback(event):budget.tick();progress(run,'N25 early/late reference',episodes_done=len(rows),episodes_planned=cfg['episodes'],cell=cell['id'],episode_step=event['step'])
                callback,capture=lane_provenance.instrument(callback)
                row,a=rollout.trajectory(ResetGuard(backend,cell['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
                    inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+cfg['continuation_steps'],record_images=False,on_replan=callback)
                if not server.cut_state or not row['valid']:raise ValueError('N25 source boundary not reached')
                a,proof=lane_provenance.finalize(capture,a)
                if not np.array_equal(a['action_xy'][:cell['cut_step']],source['action_xy'][:cell['cut_step']]):raise ValueError('executed prefix differs')
                a.update({'cut_physical__'+k:v for k,v in server.cut_state['physical'].items()})
                for q in server.queries:
                    q['valid_lanes']=min(6,row['steps']-q['step'])
                    if not 1<=q['valid_lanes']<=6:raise ValueError('query has no executed target')
                row.update(cell_id=cell['id'],source_model=cell['model'],reset_seed=cell['seed'],cut_name=cell['cut_name'],cut_step=cell['cut_step'],
                    queries=server.queries,camera_receipts=server.receipts,camera_health_all_valid=True,
                    initial_state_sha256=cell['initial_state_sha256'],cut_state_sha256=server.cut_state['sha'],cut_camera_sha256=server.cut_state['cameras'],
                    prefix_action_source='saved student commands; not teacher labels',provenance=proof)
                common.episode_unit(run,'collection',cell['id'],row=row,arrays=a)
            rows.append(row);budget.tick();progress(run,'N25 early/late reference',episodes_done=len(rows),episodes_planned=cfg['episodes'])
        reading={'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows)
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':reading,
            'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json'),'episodes':len(rows),'new_reset_states':0,'training_updates':0,'scope':cfg['scope']}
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
