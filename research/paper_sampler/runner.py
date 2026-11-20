"""Serial real DDIM25 serving, committed episodes and counted attempt ledger."""
from pathlib import Path
import time
import numpy as np
from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state, paired_effect
from research.p1_closeout.evaluation import summarize
from research.angular_supervision.runtime import Paused, Budget, progress
from research.p1_closeout.contract import read, FTE_RUNS
from . import config


class Attempts:
    def __init__(self,run,cfg):
        self.run=Path(run);self.cfg=cfg;self.path=self.run/'teacher_query_ledger.json'
        self.value=read(self.path) if self.path.exists() else {'attempted':0,'evaluation':0,'cost':0,'successful':0,'elapsed_seconds':0.}

    def begin(self,phase):
        if self.value['attempted']>=self.cfg['max_teacher_attempts'] or (phase=='evaluation' and self.value[phase]>=self.cfg['max_eval_attempts']):
            common.write_json(self.run/'BUDGET_EXHAUSTED.json',{'reason':'fixed attempted-call count','ledger':self.value})
            raise Paused('fixed attempted-call budget exhausted')
        self.value['attempted']+=1;self.value[phase]+=1
        common.write_json(self.path,self.value)

    def finish(self,elapsed):
        self.value['successful']+=1;self.value['elapsed_seconds']+=elapsed
        common.write_json(self.path,self.value)

    def check_recompute_allowance(self):
        completed=sum(common.read_json(p)['row']['teacher_online_queries']
                      for p in (self.run/'units/evaluation').glob('*.json'))
        cost=self.run/'COST_RESULT.json'
        if cost.exists():
            value=read(cost)
            completed+=1+self.cfg['cost']['warmup']+len(value['warm_raw_ms'])
        overhead=self.value['attempted']-completed
        if overhead>self.cfg.get('retry_allowance_calls',200):
            common.write_json(self.run/'BUDGET_EXHAUSTED.json',{'reason':'fixed recomputation allowance',
                'recompute_attempts':overhead,'ledger':self.value})
            raise Paused('fixed recomputation allowance exhausted; exact run retained')


class Teacher:
    def __init__(self,cfg,run,ledger,phase):
        from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
        from research.deployment_efficiency.g04_runner import apply_scheduler_override
        self.server=TeacherChunkServer(bridge.load_protocol(),device='cuda');self.server.load()
        self.applied=apply_scheduler_override(self.server.policy,cfg['scheduler_override'])
        self.cfg=cfg;self.run=Path(run);self.ledger=ledger;self.phase=phase;self.key=None;self.calls=0

    def chunk(self,window,seed=None):
        torch=self.server.torch
        seed=int(torch.randint(0,2**31-1,()).item()) if seed is None else int(seed)
        self.ledger.begin(self.phase);start=time.perf_counter()
        frames=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
        raw=np.asarray(self.server.chunk(frames,seed))
        self.ledger.finish(time.perf_counter()-start)
        if raw.shape!=(16,2) or not np.isfinite(raw).all():
            raise ValueError('invalid actual raw teacher sequence')
        if self.phase=='evaluation':
            arrays={'raw16':raw,'joint_state':np.array([[f[n] for n in common.STATE_NAMES] for f in window],dtype=np.float64)}
            for camera in ('cam_top','cam_side'):
                arrays[camera]=np.stack([np.asarray(f[camera]) for f in window])
                if min(float(x.std()) for x in arrays[camera])<2.:
                    raise ValueError('unhealthy camera observation; not a policy failure')
            common.episode_unit(self.run,'teacher_queries',f'{self.key}|attempt{self.ledger.value["attempted"]}',
                row={'episode_key':self.key,'query_index':self.calls,'seed':seed,'NFE':25,
                     'raw_slice':[1,7],'action_source':'original pretrained teacher under fixed DDIM25'},arrays=arrays)
        self.calls+=1
        return raw[1:7].astype(np.float32)

    def synchronize(self):
        self.server.torch.cuda.synchronize()

    def close(self):
        import gc
        from research.perception_lifecycle.probe import bound_release
        backend=getattr(self.server,'backend',None)
        if backend is not None:
            bound_release(backend);self.server.backend=None
        if hasattr(self.server,'policy'):
            del self.server.policy
        gc.collect()
        self.server.torch.cuda.empty_cache()


def stopped(run):
    return any((p/'STOP').exists() for p in (Path(run),config.ROOT))


def execute(cfg,run,*,pause_after_first_query=False):
    from spatial.backend import RealBackend
    from research.perception_lifecycle.probe import bound_release
    import torch
    run=Path(run);ledger=Attempts(run,cfg);budget=Budget(run,cfg['nominal_hours'])
    torch.set_num_threads(4)
    backend=None;teacher=None;rows=[]
    try:
        for entry in cfg['resets']:
            key=f'ddim25|home|{entry["seed"]}'
            saved=common.episode_unit(run,'evaluation',key)
            if saved:
                rows.append(saved[0]);continue
            budget.tick()
            ledger.check_recompute_allowance()
            if backend is None:backend=RealBackend('cuda')
            if teacher is None:teacher=Teacher(cfg,run,ledger,'evaluation')
            teacher.key=key;teacher.calls=0
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            query_receipts=[]
            def callback(event):
                query_receipts.append({'query_index':teacher.calls-1,'absolute_step':event['step'],
                    'attempt':ledger.value['attempted'], 'served_sha256':common.sha256_bytes(np.ascontiguousarray(event['chunk']).tobytes()) if hasattr(common,'sha256_bytes') else __import__('hashlib').sha256(np.ascontiguousarray(event['chunk']).tobytes()).hexdigest()})
                if pause_after_first_query and teacher.calls==1:
                    common.write_json(run/'STOP',{'reason':'isolated native pause acceptance'})
                budget.account()
                progress(run,'evaluation',episodes_done=len(rows),episodes_planned=len(cfg['resets']),seed=entry['seed'],
                    episode_step=event['step'],attempted_calls=ledger.value['attempted'],
                    pause_requested=stopped(run),pause_boundary='current episode commits before pause')
            row,arrays=rollout.trajectory(guard,teacher,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,
                max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
            if not row['valid']:raise ValueError('retained physical reset invalid')
            row.update(model='ddim25',initial_state_sha256=entry['initial_state_sha256'],teacher_online_queries=teacher.calls,
                first_success_step=row['steps'] if row['success'] else None,query_receipts=query_receipts,
                camera_scope='all raw teacher windows archived',contract_digest=cfg['digest'])
            common.atomic_npz(run/'initial_states'/f'{entry["seed"]}.npz',**guard.initial)
            common.episode_unit(run,'evaluation',key,row=row,arrays=arrays);rows.append(row)
            progress(run,'evaluation',episodes_done=len(rows),episodes_planned=len(cfg['resets']),attempted_calls=ledger.value['attempted'])
            # Independent episode seeds already reset after construction. Release
            # model and owned rendering contexts between complete units; no
            # executed action or scientific inference setting changes.
            teacher.close();teacher=None
            bound_release(backend);backend=None
            budget.tick()
        if teacher is not None:teacher.close();teacher=None
        if backend is not None:bound_release(backend);backend=None
        cost_path=run/'COST_RESULT.json'
        if not cost_path.exists():
            ledger.check_recompute_allowance()
            budget.tick();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
            teacher=Teacher(cfg,run,ledger,'cost');load_ms=(time.perf_counter()-started)*1000
            prior=read(cfg['source_p1_config']);split=read(FTE_RUNS[0]/'FTE_SPLIT.json')
            a,_=bridge.load_episode_arrays(prior['receipt'],split['train'][0]);window=bridge.window_observation(a,0)
            times=[]
            # The finite probe is one safe commit unit; manual pause is recorded and honored after it.
            for i in range(1+cfg['cost']['warmup']+cfg['cost']['repeats']):
                ledger.begin('cost')
                frames=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
                teacher.synchronize();start=time.perf_counter()
                output=np.asarray(teacher.server.chunk(frames,7301000+i))[1:7].astype(np.float32)
                teacher.synchronize();measured_ms=(time.perf_counter()-start)*1000
                ledger.finish(measured_ms/1000)
                if output.shape!=(6,2):raise ValueError('latency interface differs')
                times.append(measured_ms);budget.account()
                progress(run,'cost',samples_done=i+1,samples_planned=1+cfg['cost']['warmup']+cfg['cost']['repeats'],
                         attempted_calls=ledger.value['attempted'],pause_requested=stopped(run))
            warm=times[1+cfg['cost']['warmup']:]
            common.write_json(cost_path,{'status':'COMPLETE','model':'ddim25','parameters_total':sum(p.numel() for p in teacher.server.policy.parameters()),
                'model_load_ms':load_ms,'cold_first_call_ms':times[0],'warm_raw_ms':warm,'warm_ms_p50':float(np.median(warm)),
                'warm_ms_p95':float(np.percentile(warm,95)),'hardware':torch.cuda.get_device_name(),'torch':torch.__version__,
                'protocol':cfg['cost'],'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'end_to_end_control_frequency_claim':False})
            budget.tick()
        result={'status':'COMPLETE','rows':rows,'summary':summarize(rows),'cost':read(cost_path),
            'ledger':ledger.value,'contract_digest':cfg['digest'],'scope':cfg['scope']}
        if len(rows)==100:
            original=read(config.P1_RUN/'ANALYSIS.json')['rows']
            result['paired_vs_original']={name:paired_effect(original[name],rows) for name in ('teacher','fte_6101','fte_6102')}
        common.write_json(run/'RESULT.json',result)
        return result
    finally:
        if teacher is not None:teacher.close()
        if backend is not None:bound_release(backend)
        budget.account()
