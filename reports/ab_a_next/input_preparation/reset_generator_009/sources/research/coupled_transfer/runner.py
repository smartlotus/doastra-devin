from pathlib import Path
from collections import Counter
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state,paired_effect
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.angular_supervision.runtime import Budget,progress,Paused
from research import lane_provenance
from . import config

class WorkBudget(Budget):
    def charge(self,name,limit):
        self.tick()
        if self.state.get(name,0)>=limit:
            common.write_json(self.run/'BUDGET_EXHAUSTED.json',{'work':name,'limit':limit,'used':self.state.get(name,0)})
            raise Paused('fixed N31 work budget exhausted: '+name)
        self.state[name]=self.state.get(name,0)+1
        self.state[name+'_limit']=limit
        self.account()

def valid_initial(truth,contact):return bool(truth['dxy']>.015 and truth['yaw_error_deg']>5 and not contact)

def materialize(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=WorkBudget(run,cfg['caps_hours']['pool']);budget.tick();backend=None;accepted=[];rejected=[]
    try:
        for seed in range(cfg['pool']['low'],cfg['pool']['high']+1):
            budget.tick();saved=common.episode_unit(run,'resets',str(seed))
            if saved:row,a=saved
            else:
                if backend is None:backend=RealBackend('cuda')
                budget.charge('reset_probes',cfg['pool']['high']-cfg['pool']['low']+1)
                obs=backend.reset(common.condition_for_cell('home'),seed);truth=backend.truth(obs)
                block=backend.env.model.body('T_block').id;contact=any(rollout._contact_flags(backend,block,backend.ee))
                camera={c:camera_stats(obs[c],cfg['camera_health']) for c in ('cam_top','cam_side')}
                if not all(v['healthy'] for v in camera.values()):raise ValueError('pool camera unhealthy')
                sha,physical=physical_initial_state(backend)
                row={'seed':seed,'valid':valid_initial(truth,contact),'initial_state_sha256':sha,
                    'initial_dxy':truth['dxy'],'initial_yaw_error_deg':truth['yaw_error_deg'],'block_ee_contact':contact,
                    'camera_sha256':{c:v['sha256'] for c,v in camera.items()}}
                a={'initial_'+k:v for k,v in physical.items()}|{c:obs[c] for c in ('cam_top','cam_side')}
                common.episode_unit(run,'resets',str(seed),row=row,arrays=a)
            (accepted if row['valid'] else rejected).append(row)
            progress(run,'N31 model-blind reset pool',samples_done=len(accepted),samples_planned=cfg['pool']['count'],seed=seed)
            if len(accepted)==cfg['pool']['count']:break
        if len(accepted)!=cfg['pool']['count']:raise ValueError('fixed interval lacks required valid states; no extension')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'resets':accepted,'rejected':rejected,'model_forwards':0,'training_updates':0}
        budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
        budget.account()

class HealthyServer:
    def __init__(self,inner,threshold,budget,limit):self.inner=inner;self.threshold=threshold;self.receipts=[];self.budget=budget;self.limit=limit
    def chunk(self,window):
        receipt=[{c:camera_stats(f[c],self.threshold) for c in ('cam_top','cam_side')} for f in window]
        if not all(v['healthy'] for f in receipt for v in f.values()):raise ValueError('served camera unhealthy')
        self.receipts.append(receipt)
        private=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
        self.budget.charge('student_forwards',self.limit)
        return self.inner.chunk(private)
    def synchronize(self):self.inner.synchronize()
    def close(self):
        aux=self.inner.teacher._server.backend
        if aux is not None:bound_release(aux);self.inner.teacher._server.backend=None

def evaluate(cfg,run,*,stop_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=WorkBudget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=None;rows={};summary={};done=0
    states=common.read_json(run.parent/'pool/RESULT.json')['resets']
    try:
        for model in cfg['models']:
            server=None;values=[]
            try:
                for entry in states:
                    budget.tick();key=model+'|'+str(entry['seed']);saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        row,a=saved
                        if row['endpoint_sha256']!=cfg['endpoints'][model]['endpoint_sha256'] or row['initial_state_sha256']!=entry['initial_state_sha256'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('committed episode drift')
                    else:
                        if backend is None:backend=RealBackend('cuda')
                        if server is None:server=HealthyServer(SeededServer(cfg,cfg['endpoints'][model]['run'],'cuda'),cfg['camera_health'],budget,cfg['episodes']*((cfg['max_steps']+5)//6))
                        server.receipts=[];guard=ResetGuard(backend,entry['initial_state_sha256'])
                        def callback(event):
                            budget.tick();progress(run,'N31 unseen home H6',episodes_done=done,episodes_planned=cfg['episodes'],model=model,seed=entry['seed'],episode_step=event['step'])
                            if event['step']==0:
                                hashes=[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in event['window']]
                                if any(h!=entry['camera_sha256'] for h in hashes):raise ValueError('model input differs from materialized initial cameras')
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                            inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                        a,proof=lane_provenance.finalize(capture,a)
                        if not row['valid']:raise ValueError('evaluated reset invalid')
                        a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                        row.update(model=model,initial_state_sha256=entry['initial_state_sha256'],endpoint_sha256=cfg['endpoints'][model]['endpoint_sha256'],
                            camera_health_all_valid=True,camera_receipts=server.receipts,provenance=proof)
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    values.append(row);done+=1
                    progress(run,'N31 unseen home H6',episodes_done=done,episodes_planned=cfg['episodes']);budget.tick()
                    if stop_after is not None and done==stop_after:
                        common.write_json(run.parent/'STOP',{'reason':'N31 native actual episode STOP'})
                        budget.tick()
                rows[model]=values
                summary[model]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':sum(not r['valid'] for r in values),
                    'failure_stages':dict(Counter(r['stage'] for r in values if not r['success']))}
            finally:
                if server is not None:server.close()
        effects={str(s):paired_effect(rows[f'control_{s}'],rows[f'candidate_{s}'],bootstrap_seed=cfg['gate']['bootstrap_seed']) for s in cfg['seeds']}
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'summary':summary,'contrasts':effects,
            'reading':config.decide(cfg,summary,effects),'episodes':done,'rows':rows,'teacher_action_queries':0,'training_updates':0,'scope':cfg['scope']}
        budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
        budget.account()

