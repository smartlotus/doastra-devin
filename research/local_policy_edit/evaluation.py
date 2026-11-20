from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.banked_rotation.runner import PairServer
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import bound_release
from research.angular_supervision.runtime import Budget,progress,Paused
from research import lane_provenance
from . import config,model


def execute(cfg,run,*,pause_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,.5);rows=[];backend=inner=None
    if pause_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('native pause only')
    try:
        for index,name in enumerate(cfg['models']):
            for state in (cfg['states'] if index%2==0 else list(reversed(cfg['states']))):
                key=name+'|'+state['id'];saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,a=saved
                    if row['contract_digest']!=cfg['digest'] or row['patch_sha256']!=common.sha256_file(cfg['patch_file']) or not lane_provenance.reconcile(a)['matches']:raise ValueError('committed edit unit drift')
                    rows.append(row);continue
                budget.tick()
                count=common.read_json(run/'CALLS.json')['attempted'] if (run/'CALLS.json').exists() else 0
                if count-sum(r['policy_generations'] for r in rows)>cfg['replay_allowance']:raise Paused('registered replay allowance retained/exhausted')
                backend=RealBackend('cuda');inner=model.Server(cfg,name,run)
                source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])[1]
                bank=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
                def forbidden_teacher():raise ValueError('local edit admits no online teacher sampling')
                pair=PairServer(cfg,run,dict(state,model=name),'student',source,backend,budget,bank,forbidden_teacher,lambda:inner)
                guard=ResetGuard(backend,state['initial_state_sha256'])
                def callback(e):
                    budget.tick();progress(run,'failure-local policy editing',model=name,state_id=state['id'],episode_step=e['step'],episodes_done=len(rows),episodes_planned=cfg['episodes'])
                callback,capture=lane_provenance.instrument(callback)
                row,a=rollout.trajectory(guard,pair,condition=common.condition_for_cell('home'),reset_seed=state['seed'],
                    inference_seed=1000000+state['seed'],mode='h6',horizon=6,executed_length=6,
                    max_steps=state['cut_step']+state['continuation_steps'],record_images=False,on_replan=callback)
                if not row['valid'] or not pair.cut:raise ValueError('banked physical cut not admitted')
                a,proof=lane_provenance.finalize(capture,a)
                trace=inner.trace
                for f in ('z','base','prediction','out','index','gate','weight','new_distance','old_distance'):
                    a['edit_'+f]=np.asarray([t[f] for t in trace])
                a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                a.update({'cut_physical__'+k:v for k,v in pair.cut['physical'].items()})
                row.update(model=name,state_id=state['id'],contract_digest=cfg['digest'],patch_sha256=common.sha256_file(cfg['patch_file']),
                    base_sha256=cfg['base'][name.rsplit('_',1)[1]]['sha256'],cut_step=state['cut_step'],
                    initial_state_sha256=guard.fingerprint,cut_physical_sha256=pair.cut['sha'],first_policy_input_sha256=pair.first_input_sha,
                    camera_receipts=pair.receipts,camera_health_all_valid=True,provenance=proof,teacher_action_queries=0,
                    policy_generations=len(trace),optimizer_updates=0)
                common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row)
                inner.close();inner=None;bound_release(backend);backend=None
                progress(run,'failure-local policy editing',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                if pause_after==len(rows):common.write_json(run/'STOP',{'reason':'native committed-unit pause proof'})
                budget.tick()
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':len(rows),'rows':rows,
                'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows),
                'attempted_calls':common.read_json(run/'CALLS.json')['attempted'],'teacher_action_queries':0,'optimizer_updates':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if inner is not None:inner.close()
        if backend is not None:bound_release(backend)
        budget.account()
