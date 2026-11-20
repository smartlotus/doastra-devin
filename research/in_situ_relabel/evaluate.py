"""N13 episode transactions, durable attempted queries and exact action labels."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.baseline_stability.compute import SeededServer
from research.perception_lifecycle.probe import camera_stats, bound_release
from research import lane_provenance
from research.fte_followup.recovery_validation import ResetGuard
from research.p1_closeout.runtime import Budget, Paused, progress
from research.matched_execution_loss import config as n11
from research.teacher_reachability import config as n12
from . import config


def query_ledger(run, cfg):
    path=Path(run)/'teacher_query_ledger.json'
    ledger=common.read_json(path) if path.exists() else {'attempted_calls':0,'cap_calls':cfg['query_cap']}
    if ledger['cap_calls'] != cfg['query_cap']: raise ValueError('N13 query cap drift')
    # r4 reserved one legacy attempt at step zero before its budget API failure.
    if 'phase_attempts' not in ledger:
        if ledger['attempted_calls'] not in (0,1): raise ValueError('unreconciled legacy query ledger')
        ledger['phase_attempts']={k:0 for k in cfg['phase_caps']}
        if ledger['attempted_calls']:
            source=Path(run)/'query_000.npz'
            if not source.exists():raise ValueError('legacy label evidence missing')
            chosen=next(x['reset'] for x in n12.load()['selection'] if x['reset']['seed']==cfg['selection'][0]['reset_seed'])
            phase=config.phase({'truth':{'dxy':chosen['initial_dxy'],'yaw_error_deg':chosen['initial_yaw_error_deg']},'contact_now':False})
            ledger['phase_attempts'][phase]=1
            ledger['legacy_uncommitted_queries']=[{'attempt':1,'file':'query_000.npz','sha256':common.sha256_file(source),'phase':phase}]
        common.write_json(path,ledger)
    return ledger


def reserve_query(run,cfg,phase):
    ledger=query_ledger(run,cfg)
    if ledger['attempted_calls'] >= cfg['query_cap']: return None
    if ledger['phase_attempts'][phase] >= cfg['phase_caps'][phase]: return None
    ledger['attempted_calls']+=1; ledger['phase_attempts'][phase]+=1
    common.write_json(Path(run)/'teacher_query_ledger.json',ledger)
    return ledger['attempted_calls']


class HealthyStudent:
    def __init__(self,inner,threshold): self.inner=inner; self.threshold=threshold; self.receipts=[]
    def chunk(self,window):
        receipt=[{cam:camera_stats(frame[cam],self.threshold) for cam in ('cam_top','cam_side')} for frame in window]
        if not all(v['healthy'] for frame in receipt for v in frame.values()): raise ValueError('N13 unhealthy student camera')
        self.receipts.append(receipt)
        return self.inner.chunk(window)
    def synchronize(self): self.inner.synchronize()
    def close(self):
        backend=self.inner.teacher._server.backend
        if backend is not None: bound_release(backend); self.inner.teacher._server.backend=None


class RawTeacher:
    def __init__(self): self.inner=rollout.TeacherSixServer('cuda')
    def raw(self,window):
        seed=int(self.inner.server.torch.randint(0,2**31-1,()).item())
        return self.inner.server.chunk(window,seed),seed
    def close(self):
        backend=self.inner.server.backend
        if backend is not None: bound_release(backend); self.inner.server.backend=None


def verify_unit(run,row,arrays,initial_hash):
    if row['initial_state_sha256'] != initial_hash or not row['valid'] or not row['camera_health_all_valid']:
        raise ValueError('N13 committed state/camera validity drift')
    if not lane_provenance.reconcile(arrays)['matches']: raise ValueError('N13 committed action drift')
    for query in row['queries']:
        path=Path(run)/query['file']
        if common.sha256_file(path)!=query['sha256']: raise ValueError('N13 label file drift')
        with np.load(path,allow_pickle=False) as data:
            if not np.array_equal(data['label'],data['teacher_raw_chunk'][1:7]): raise ValueError('N13 raw slice drift')
            if not np.isfinite(data['label']).all(): raise ValueError('N13 nonfinite committed label')


def execute(cfg,run,*,backend_factory=None,student_factory=None,teacher_factory=None,trajectory=None,guard_factory=None,stop_after=None):
    from spatial.backend import RealBackend
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    budget=Budget(run,cfg['cap_hours']); backend=student=teacher=None;rows=[]
    entries={x['reset']['seed']:x['reset'] for x in n12.load()['selection']}
    query_ledger(run,cfg)
    try:
        for selected in cfg['selection']:
            budget.tick();seed=selected['reset_seed'];initial_hash=entries[seed]['initial_state_sha256'];key=f"{cfg['student_model']}|{seed}|h6"
            saved=common.episode_unit(run,'relabel',key)
            if saved:
                verify_unit(run,*saved,initial_hash);rows.append(saved[0]);continue
            if backend is None:
                backend=(backend_factory or RealBackend)('cuda')
                inner=(student_factory or (lambda:SeededServer(n11.load(),Path(cfg['student_run']),'cuda')))()
                student=HealthyStudent(inner,cfg['camera_health'])
                teacher=(teacher_factory or RawTeacher)()
            student.receipts=[];queries=[];labels=[];student_chunks=[]
            def on_replan(event):
                budget.tick()
                progress(run.parent,'N13 in-situ relabel',episodes_done=len(rows),episodes_planned=6,reset_seed=seed,episode_step=event['step'],query_attempts=query_ledger(run,cfg)['attempted_calls'])
                if len(queries)>=cfg['queries_per_episode']: return
                phase=config.phase(event);attempt=reserve_query(run,cfg,phase)
                if attempt is None:return
                original=[{k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in f.items()} for f in event['window']]
                private=[dict(f,cam_top=f['cam_top'].copy(),cam_side=f['cam_side'].copy()) for f in original]
                raw,teacher_seed=teacher.raw(private);raw=np.asarray(raw,dtype=np.float32)
                if raw.shape!=(16,2) or not np.isfinite(raw).all():raise ValueError('N13 invalid teacher raw chunk')
                label=raw[1:7];student6=np.asarray(event['chunk'],dtype=np.float32)[:6]
                file=f'queries/attempt_{attempt:04d}.npz';path=run/file
                if path.exists():raise ValueError('refusing overwrite of attempted query')
                common.atomic_npz(path,teacher_raw_chunk=raw,label=label,student_chunk6=student6,
                    cam_top_prev=original[0]['cam_top'],cam_top=original[1]['cam_top'],cam_side_prev=original[0]['cam_side'],cam_side=original[1]['cam_side'],
                    joint_state=np.asarray([[f[k] for k in common.STATE_NAMES] for f in original],dtype=np.float32))
                query={'attempt':attempt,'step':event['step'],'reset_seed':seed,'phase':phase,'teacher_seed':teacher_seed,'file':file,'sha256':common.sha256_file(path),
                    'label_valid':True,'mean_abs_error_m':float(np.abs(label-student6).mean()),'recovery_effect':None}
                common.write_json(path.with_suffix('.json'),query)
                queries.append(query);labels.append(label);student_chunks.append(student6)
                budget.tick()
            callback,capture=lane_provenance.instrument(on_replan)
            guard=(guard_factory or ResetGuard)(backend,initial_hash)
            row,arrays=(trajectory or rollout.trajectory)(guard,student,condition=common.condition_for_cell('home'),reset_seed=seed,inference_seed=1000000+seed,
                mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
            arrays,proof=lane_provenance.finalize(capture,arrays)
            if not row['valid']:raise ValueError('N13 invalid reset')
            row.update(model=cfg['student_model'],phase_group=selected['phase_group'],initial_state_sha256=initial_hash,camera_health_all_valid=True,
                camera_receipts=student.receipts,provenance=proof,queries=queries,teacher_calls=len(queries),on_policy_success=bool(row['success']))
            arrays.update(labels=np.asarray(labels,dtype=np.float32).reshape(-1,6,2),student_chunks6=np.asarray(student_chunks,dtype=np.float32).reshape(-1,6,2))
            common.episode_unit(run,'relabel',key,row=row,arrays=arrays);rows.append(row)
            progress(run.parent,'N13 in-situ relabel',episodes_done=len(rows),episodes_planned=6,query_attempts=query_ledger(run,cfg)['attempted_calls'])
            budget.tick()
            if stop_after is not None and len(rows)>=stop_after: raise Paused('development stop after committed episode')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(rows),'episodes':len(rows),
            'teacher_query_ledger':query_ledger(run,cfg),'training_updates':0,'scope':cfg['scope']}
        budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        try:
            if teacher is not None:teacher.close()
        finally:
            try:
                if student is not None:student.close()
            finally:
                if backend is not None:bound_release(backend)
