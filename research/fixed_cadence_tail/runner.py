from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research import lane_provenance
from research.p1_closeout.runtime import Budget,progress,Paused
from . import config

def transform(raw,step,variant,prefix=600):
    raw=np.asarray(raw);applied=raw.copy()
    if variant not in ('original','repeat_fifth'):raise ValueError('unknown tail variant')
    if raw.shape!=(6,2) or not np.isfinite(raw).all():raise ValueError('invalid raw chunk')
    if step>=prefix and variant=='repeat_fifth':applied[5]=raw[4]
    return applied

def verify_transform(arrays,variant,prefix=600):
    steps=arrays['captured_replan_steps'];raw=arrays['raw_predicted_chunks'];applied=arrays['captured_predicted_chunks']
    if raw.shape!=applied.shape or len(raw)!=len(steps):raise ValueError('raw/applied count mismatch')
    for s,r,a in zip(steps,raw,applied):
        if not np.array_equal(transform(r,int(s),variant,prefix),a):raise ValueError('raw/applied transformation mismatch')
    if not np.array_equal(steps,np.arange(0,len(arrays['action_xy']),6)):raise ValueError('six-step cadence mismatch')
    proof=lane_provenance.reconcile(arrays)
    if not proof['matches']:raise ValueError('applied/executed provenance mismatch')
    return proof

class Server:
    def __init__(self,cfg,source,inner,variant):
        self.cfg,self.source,self.inner,self.variant=cfg,source,inner,variant
        self.calls=0;self.raw=[];self.receipts=[]
    def chunk(self,window):
        step=self.calls*6;self.calls+=1
        receipts=[{c:camera_stats(frame[c],self.cfg['camera_health']) for c in ('cam_top','cam_side')} for frame in window]
        if not all(x['healthy'] for f in receipts for x in f.values()):raise ValueError('unhealthy served camera')
        self.receipts.append(receipts)
        if step<self.cfg['prefix_steps']:raw=self.source['action_xy'][step:step+6].copy()
        else:
            private=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
            raw=self.inner.chunk(private)
        self.raw.append(np.asarray(raw,dtype=np.float64).copy())
        return transform(raw,step,self.variant,self.cfg['prefix_steps'])
    def synchronize(self):self.inner.synchronize()

def execute(cfg,run,*,stop_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();rows=[];backend=None
    source=common.episode_unit(cfg['source']['source_run'],'relabel',cfg['source']['source_key'])[1]
    try:
        for index,model in enumerate(cfg['models']):
            variants=cfg['variants'] if index%2==0 else list(reversed(cfg['variants']))
            for variant in variants:
                budget.tick();key=model+'|'+variant
                saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,a=saved;verify_transform(a,variant,cfg['prefix_steps'])
                    if row['endpoint_sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('saved endpoint identity mismatch')
                else:
                    if backend is None:backend=RealBackend('cuda')
                    inner=SeededServer(cfg,cfg['endpoints'][model]['run'],'cuda')
                    try:
                        server=Server(cfg,source,inner,variant);late={}
                        def callback(event):
                            budget.tick();step=event['step']
                            progress(run,'N22 fixed-cadence tail',episodes_done=len(rows),episodes_planned=cfg['episodes'],model=model,variant=variant,episode_step=step)
                            if step<=cfg['prefix_steps']:
                                for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                                    if not np.allclose(event['truth'][field],source[field][step],atol=1e-8,rtol=0):raise ValueError('prefix dynamics mismatch: '+field)
                            if step==cfg['prefix_steps']:
                                sha,physical=physical_initial_state(backend)
                                hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']]
                                if sha!=cfg['late_state_sha256'] or hashes!=cfg['late_camera_sha256']:raise ValueError('late boundary mismatch')
                                late.update(sha=sha,physical=physical,hashes=hashes)
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(ResetGuard(backend,cfg['initial_state_sha256']),server,
                            condition=common.condition_for_cell('home'),reset_seed=cfg['source']['seed'],inference_seed=1000000+cfg['source']['seed'],
                            mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                        if not late or not row['valid']:raise ValueError('paired boundary not reached')
                        a,proof=lane_provenance.finalize(capture,a)
                        a['raw_predicted_chunks']=np.stack(server.raw)
                        verify_transform(a,variant,cfg['prefix_steps'])
                        if not np.array_equal(a['action_xy'][:600],source['action_xy'][:600]):raise ValueError('prefix action mismatch')
                        a.update({'late_physical__'+k:v for k,v in late['physical'].items()})
                        row.update(model=model,variant=variant,endpoint_sha256=cfg['endpoints'][model]['endpoint_sha256'],
                            late_state_sha256=late['sha'],late_camera_sha256=late['hashes'],camera_receipts=server.receipts,
                            camera_health_all_valid=True,provenance=proof,policy_calls=len(server.raw)-100,
                            action_source='saved prefix, then raw endpoint or registered repeat-fifth transform')
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    finally:
                        aux=inner.teacher._server.backend
                        if aux is not None:bound_release(aux);inner.teacher._server.backend=None
                rows.append(row);budget.tick()
                progress(run,'N22 fixed-cadence tail',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                if stop_after is not None and len(rows)==stop_after:raise Paused('N22 engineering committed-episode boundary')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'reading':config.decide(cfg,rows),
            'teacher_action_queries':0,'new_reset_states':0,'training_updates':0,'episodes':len(rows),'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
