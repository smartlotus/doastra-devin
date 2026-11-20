from pathlib import Path
from collections import Counter
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state,paired_effect
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.p1_closeout.runtime import Budget,progress
from research import lane_provenance
from . import config

def materialize(cfg,run,*,backend_factory=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['caps_hours']['pool']);budget.tick();backend=None;accepted=[];rejected=[]
    try:
        for seed in range(cfg['pool']['low'],cfg['pool']['high']+1):
            budget.tick();key=str(seed);saved=common.episode_unit(run,'resets',key)
            if saved:row,arrays=saved
            else:
                if backend is None:backend=(backend_factory or RealBackend)('cuda')
                obs=backend.reset(common.condition_for_cell('home'),seed);truth=backend.truth(obs)
                block=backend.env.model.body('T_block').id
                contact=any(rollout._contact_flags(backend,block,backend.ee))
                healthy=all(camera_stats(obs[c],cfg['camera_health'])['healthy'] for c in ('cam_top','cam_side'))
                if not healthy:raise ValueError('N15 reset materialization unhealthy camera')
                sha,physical=physical_initial_state(backend)
                row={'seed':seed,'valid':bool(truth['dxy']>.015 and truth['yaw_error_deg']>5 and not contact),'initial_state_sha256':sha,
                    'initial_dxy':float(truth['dxy']),'initial_yaw_error_deg':float(truth['yaw_error_deg']),'block_ee_contact':contact}
                arrays={'initial_'+k:v for k,v in physical.items()}|{c:obs[c] for c in ('cam_top','cam_side')}
                common.episode_unit(run,'resets',key,row=row,arrays=arrays)
            (accepted if row['valid'] else rejected).append(row)
            progress(run,'N15 model-blind fresh home states',samples_done=len(accepted),samples_planned=cfg['pool']['count'],seed=seed)
            if len(accepted)==cfg['pool']['count']:break
        if len(accepted)!=cfg['pool']['count']:raise ValueError('N15 fixed interval lacks twenty valid states; do not enlarge')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'resets':accepted,'rejected':rejected,'model_forwards':0,'training_updates':0}
        common.write_json(run/'RESULT.json',result);budget.tick();return result
    finally:
        if backend is not None:bound_release(backend)

class HealthyServer:
    def __init__(self,inner,threshold):self.inner=inner;self.threshold=threshold;self.receipts=[]
    def chunk(self,window):
        receipt=[{c:camera_stats(f[c],self.threshold) for c in ('cam_top','cam_side')} for f in window]
        if not all(x['healthy'] for f in receipt for x in f.values()):raise ValueError('N15 evaluation unhealthy camera')
        self.receipts.append(receipt);return self.inner.chunk(window)
    def synchronize(self):self.inner.synchronize()
    def close(self):
        backend=self.inner.teacher._server.backend
        if backend is not None:bound_release(backend);self.inner.teacher._server.backend=None

def evaluate(cfg,run,*,backend_factory=None,server_factory=None,trajectory=None):
    from spatial.backend import RealBackend
    run=Path(run);root=run.parent;budget=Budget(run,cfg['caps_hours']['evaluation']);budget.tick();backend=None;rows={};summary={};done=0
    states=common.read_json(root/'pool/RESULT.json')['resets']
    try:
        for model in cfg['models']:
            server=None;values=[]
            try:
                for entry in states:
                    budget.tick();key=f'{model}|{entry["seed"]}';saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        row,arrays=saved
                        if row['initial_state_sha256']!=entry['initial_state_sha256'] or not lane_provenance.reconcile(arrays)['matches'] or not row['camera_health_all_valid']:raise ValueError('N15 committed evaluation drift')
                    else:
                        if backend is None:backend=(backend_factory or RealBackend)('cuda')
                        if server is None:
                            source=root/'training'/model;receipt=common.read_json(source/'RESULT.json')
                            if receipt['contract_digest']!=cfg['digest'] or receipt['updates']!=cfg['train']['updates']:raise ValueError('N15 served endpoint identity mismatch')
                            server=HealthyServer((server_factory or (lambda model:SeededServer(cfg,source,'cuda')))(model),cfg['camera_health'])
                        server.receipts=[];guard=ResetGuard(backend,entry['initial_state_sha256'])
                        def callback(event):budget.tick();progress(run,'N15 fresh development H6',episodes_done=done,episodes_planned=cfg['episodes'],model=model,seed=entry['seed'],episode_step=event['step'])
                        callback,capture=lane_provenance.instrument(callback)
                        row,arrays=(trajectory or rollout.trajectory)(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],
                            mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
                        arrays,proof=lane_provenance.finalize(capture,arrays)
                        if not row['valid']:raise ValueError('N15 invalid evaluated reset')
                        row.update(model=model,initial_state_sha256=entry['initial_state_sha256'],camera_receipts=server.receipts,camera_health_all_valid=True,provenance=proof)
                        common.episode_unit(run,'evaluation',key,row=row,arrays=arrays)
                    values.append(row);done+=1;progress(run,'N15 fresh development H6',episodes_done=done,episodes_planned=cfg['episodes'],model=model)
                rows[model]=values;summary[model]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':sum(not r['valid'] for r in values),
                    'failure_stages':dict(Counter(r['stage'] for r in values if not r['success']))}
            finally:
                if server is not None:server.close()
                import gc,torch
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        effects={str(s):paired_effect(rows[f'control_{s}'],rows[f'candidate_{s}'],bootstrap_seed=cfg['gate']['bootstrap_seed']) for s in cfg['seeds']}
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'summary':summary,'contrasts':effects,'reading':config.decide(cfg,summary,effects),'episodes':done,'rows':rows,
            'teacher_action_queries':0,'scope':cfg['scope']};budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
