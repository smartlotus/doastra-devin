from copy import deepcopy
from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.banked_rotation.runner import PairServer
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import bound_release
from research import lane_provenance
from .runtime import Budget,progress
from . import config


def forbidden_teacher():
    raise ValueError('N33 admits zero teacher action queries')


def execute(cfg,run):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['caps_hours']['evaluation']);backend=None;rows=[]
    try:
        for model_index,model in enumerate(cfg['models']):
            inner=None;endpoint=run.parent/'training'/model
            pointer=common.read_json(endpoint/'CHECKPOINT.json')['current']
            states=cfg['states'] if model_index%2==0 else list(reversed(cfg['states']))
            try:
                for state in states:
                    budget.tick();key=model+'|'+state['id']
                    saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        row,a=saved
                        if row['endpoint_sha256']!=pointer['sha256'] or not lane_provenance.reconcile(a)['matches']:
                            raise ValueError('committed N33 endpoint/action identity')
                    else:
                        if backend is None:backend=RealBackend('cuda')
                        if inner is None:inner=SeededServer(cfg,endpoint,'cuda')
                        source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])[1]
                        bank=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
                        cell=dict(state,model=model)
                        server=PairServer(cfg,run,cell,'student',source,backend,budget,bank,forbidden_teacher,lambda:inner)
                        guard=ResetGuard(backend,state['initial_state_sha256'])
                        def callback(event):
                            budget.tick()
                            progress(run,'N33 paired known-state H6',model=model,state_id=state['id'],episode_step=event['step'],
                                episodes_done=len(rows),episodes_planned=cfg['episodes'])
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=state['seed'],
                            inference_seed=1000000+state['seed'],mode='h6',horizon=6,executed_length=6,
                            max_steps=state['cut_step']+state['continuation_steps'],record_images=False,on_replan=callback)
                        if not row['valid'] or not server.cut:raise ValueError('known-state bank cut not admitted')
                        a,proof=lane_provenance.finalize(capture,a)
                        a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                        a.update({'cut_physical__'+k:v for k,v in server.cut['physical'].items()})
                        row.update(model=model,state_id=state['id'],endpoint_sha256=pointer['sha256'],cut_step=state['cut_step'],
                            initial_state_sha256=guard.fingerprint,cut_physical_sha256=server.cut['sha'],first_policy_input_sha256=server.first_input_sha,
                            camera_receipts=server.receipts,camera_health_all_valid=True,provenance=proof,teacher_action_queries=0)
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    rows.append(row);budget.tick()
                    progress(run,'N33 paired known-state H6',episodes_done=len(rows),episodes_planned=cfg['episodes'])
            finally:
                if inner is not None and inner.teacher._server.backend is not None:
                    bound_release(inner.teacher._server.backend);inner.teacher._server.backend=None
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'episodes':len(rows),
            'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows),
            'teacher_action_queries':0,'new_reset_states':0,'elapsed_time_is_advisory':False,'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result)
        return result
    finally:
        if backend is not None:bound_release(backend)
        budget.account()
