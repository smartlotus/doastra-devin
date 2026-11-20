from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.local_policy_edit.model import Server as BaseServer
from research.local_policy_edit_v2.model import Server as EditServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state,paired_effect
from research.angular_supervision.runtime import Budget,Paused,progress
from research.perception_lifecycle.probe import bound_release,camera_stats
from research import lane_provenance
from . import config


def materialize():
    from spatial.backend import RealBackend
    from research.p1_closeout.contract import seed_audit
    path=config.RUN/'states/RESETS_MATERIALIZED.json'
    if path.exists():raise ValueError('retained fresh state selection must not be replaced')
    audit=seed_audit(config.BASE,config.SPAN,ignore_paths=(config.PLAN,config.REPORT,config.RUN))
    backend=None
    with common.worker_session(config.RUN/'states',stage='blind valid reset materialization',device='cuda'):
        try:
            backend=RealBackend('cuda')
            payload=rollout.materialize_dev_resets(backend,count=20,base_seed=config.BASE,max_probe=config.SPAN,condition=common.condition_for_cell('home'))
            for r in payload['resets']:
                backend.reset(common.condition_for_cell('home'),r['seed']);r['initial_state_sha256']=physical_initial_state(backend)[0]
            payload.update(purpose='fixed fresh full-reset evaluation;eligibility only,no learned policy or oracle called',seed_audit=audit)
            common.write_json(path,payload)
        finally:
            if backend is not None:bound_release(backend)
    print('Fresh states fixed before policy outcomes:20 eligible reset fingerprints.')


def execute(cfg,run,*,pause_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,1.);rows=[];inner=backend=None
    if pause_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('engineering pause only')
    try:
        for mi,name in enumerate(cfg['models']):
            for r in (cfg['resets'] if mi%2==0 else list(reversed(cfg['resets']))):
                key=name+'|home|'+str(r['seed']);saved=common.episode_unit(run,'evaluation',key)
                if saved:
                    row,a=saved
                    if row['contract_digest']!=cfg['digest'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('committed fresh identity/actions drift')
                    rows.append(row);continue
                budget.tick()
                calls=common.read_json(run/'CALLS.json')['attempted'] if (run/'CALLS.json').exists() else 0
                if calls-sum(v['policy_generations'] for v in rows)>cfg['replay_allowance']:raise Paused('fresh replay allowance exhausted;exact run retained')
                backend=RealBackend('cuda')
                if inner is None:
                    inner=(BaseServer if name.startswith('base_') else EditServer)(cfg,name,run)
                inner.trace=[]
                guard=ResetGuard(backend,r['initial_state_sha256']);receipts=[]
                class Observed:
                    def synchronize(self):inner.synchronize()
                    def chunk(self,w):
                        receipts.append([{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in w])
                        if not all(v['healthy'] for f in receipts[-1] for v in f.values()):raise ValueError('fresh camera health')
                        return inner.chunk(w)
                def callback(e):budget.tick();progress(run,'fresh paired base/soft/hard',model=name,reset_seed=r['seed'],episode_step=e['step'],episodes_done=len(rows),episodes_planned=cfg['episodes'])
                callback,capture=lane_provenance.instrument(callback)
                row,a=rollout.trajectory(guard,Observed(),condition=common.condition_for_cell('home'),reset_seed=r['seed'],
                    inference_seed=1000000+r['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],on_replan=callback)
                if not row['valid']:raise ValueError('fresh eligible reset became invalid')
                a,proof=lane_provenance.finalize(capture,a)
                for f in ('z','base','prediction','out','index','gate','weight','new_distance','old_distance'):a['edit_'+f]=np.asarray([t[f] for t in inner.trace])
                a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                row.update(model=name,contract_digest=cfg['digest'],initial_state_sha256=guard.fingerprint,
                    base_sha256=cfg['base'][name.rsplit('_',1)[1]]['sha256'],patch_sha256=common.sha256_file(cfg['patch_file']),
                    policy_generations=len(inner.trace),camera_receipts=receipts,teacher_action_queries=0,optimizer_updates=0,provenance=proof)
                common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row)
                bound_release(backend);backend=None
                progress(run,'fresh paired base/soft/hard',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                if pause_after==len(rows):common.write_json(run/'STOP',{'reason':'native committed-unit pause'})
                budget.tick()
            if inner is not None:inner.close();inner=None
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':len(rows),'rows':rows,'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else decide(cfg,rows),
                'attempted_calls':common.read_json(run/'CALLS.json')['attempted'],'teacher_action_queries':0,'optimizer_updates':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if inner is not None:inner.close()
        if backend is not None:bound_release(backend)
        budget.account()


def decide(cfg,rows):
    effects={};calibrated=True
    for s in cfg['seeds']:
        groups={a:[r for r in rows if r['model']==f'{a}_{s}'] for a in ('base','softself','hardself')}
        calibrated &= sum(r['success'] for r in groups['base'])>=4
        for a in ('softself','hardself'):effects[f'{a}_{s}_minus_base']=paired_effect(groups['base'],groups[a])
    positive=all(effects[f'hardself_{s}_minus_base']['paired_bootstrap_95_percent_interval_pp'][0]>0 for s in cfg['seeds'])
    return {'reading':'fresh_hard_edit_signal' if calibrated and positive else 'fresh_transfer_not_established','baseline_calibrated':calibrated,
            'effects':effects,'scope':'new-reset uncertainty conditional on these two retained heads;not an independent training cohort or cross-task confirmation'}
