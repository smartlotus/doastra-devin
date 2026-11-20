"""Committed-episode G1 readout evaluator, shared by native and formal scopes."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.fte_followup.recovery_validation import ResetGuard, paired_effect
from research.angular_supervision.runtime import Budget, Paused, progress
from research.perception_lifecycle.probe import bound_release, camera_stats
from research.shared_cut.runner import dedicated_backends
from research import lane_provenance
from .server import Server


def materialize():
    from . import config
    from research.p1_closeout.contract import seed_audit
    from research.fte_followup.recovery_validation import physical_initial_state
    path=config.RUN/'states/RESETS_MATERIALIZED.json'
    if path.exists():raise ValueError('existing blind state selection retained')
    proof=seed_audit(config.BASE,config.SPAN,ignore_paths=(config.PLAN,config.REPORT,config.RUN))
    backend=None
    with common.worker_session(config.RUN/'states',stage='G1 blind valid-state materialization',device='cuda'):
        with dedicated_backends() as identities:
            from spatial.backend import RealBackend
            try:
                backend=RealBackend('cuda:0')
                payload=rollout.materialize_dev_resets(backend,count=20,base_seed=config.BASE,max_probe=config.SPAN,
                    condition=common.condition_for_cell('home'))
                for r in payload['resets']:
                    backend.reset(common.condition_for_cell('home'),r['seed']);r['initial_state_sha256']=physical_initial_state(backend)[0]
                payload.update(seed_audit=proof,policy_queries=0,purpose='geometric eligibility only',dedicated_gpu=identities)
                common.write_json(path,payload)
            finally:
                if backend is not None:bound_release(backend)
    print('20 eligible states fixed without policy queries.')


def decide(cfg,rows):
    if cfg.get('engineering_only'):return {},'engineering_only'
    effects={str(s):paired_effect([r for r in rows if r['model']==f'sample_{s}'],
                                 [r for r in rows if r['model']==f'component_center_{s}']) for s in (6101,6102)}
    # Holm adjustment for the two declared contrasts, retaining pointwise CIs.
    ordered=sorted(effects,key=lambda k:effects[k]['exact_two_sided_mcnemar_p']);previous=0.
    for i,k in enumerate(ordered):
        previous=max(previous,min(1.,(2-i)*effects[k]['exact_two_sided_mcnemar_p']))
        effects[k]['holm_two_contrast_p']=previous
    return effects,('noise_removal_signal' if all(v['paired_bootstrap_95_percent_interval_pp'][0]>0 for v in effects.values()) else 'noise_removal_not_established')


def execute(cfg, run, pause_after=None):
    run=Path(run)
    if pause_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):
        raise ValueError('pause injection only in native qualification')
    budget=Budget(run,1.); rows=[]; backend=inner=None; identities=[]
    try:
        with dedicated_backends() as identities:
            from spatial.backend import RealBackend
            for name in cfg['models']:
                for r in cfg['resets']:
                    key=name+'|home|'+str(r['seed'])
                    saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        row,a=saved
                        if row['contract_digest']!=cfg['digest'] or not lane_provenance.reconcile(a)['matches']:
                            raise ValueError('committed G1 readout unit changed')
                        rows.append(row); continue
                    budget.tick()
                    calls=common.read_json(run/'CALLS.json')['attempted'] if (run/'CALLS.json').exists() else 0
                    if calls-sum(x['policy_generations'] for x in rows)>cfg['replay_allowance']:
                        raise Paused('G1 readout replay allowance exhausted; preserve exact run')
                    backend=RealBackend('cuda:0')
                    if inner is None: inner=Server(cfg,name,run)
                    inner.trace=[]; receipts=[]
                    guard=ResetGuard(backend,r['initial_state_sha256'])
                    class Observed:
                        def synchronize(self): inner.synchronize()
                        def chunk(self,window):
                            budget.tick()
                            receipt=[{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window]
                            if not all(v['healthy'] for f in receipt for v in f.values()): raise ValueError('unhealthy G1 camera')
                            receipts.append(receipt)
                            return inner.chunk(window)
                    def callback(event):
                        budget.tick();progress(run,'G1 noise removal',model=name,reset_seed=r['seed'],
                            episode_step=event['step'],episodes_done=len(rows),episodes_planned=cfg['episodes'])
                    callback,capture=lane_provenance.instrument(callback)
                    row,a=rollout.trajectory(guard,Observed(),condition=common.condition_for_cell('home'),reset_seed=r['seed'],
                        inference_seed=1000000+r['seed'],mode='h6',horizon=6,executed_length=6,
                        max_steps=cfg['max_steps'],on_replan=callback)
                    if not row['valid']: raise ValueError('registered reset is invalid')
                    a,proof=lane_provenance.finalize(capture,a)
                    for field in ('z','component','center','noise','logits','logstd','sampled','normalized','out'):
                        a['mixture_'+field]=np.asarray([t[field] for t in inner.trace])
                    a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                    row.update(model=name,contract_digest=cfg['digest'],initial_state_sha256=guard.fingerprint,
                        endpoint_sha256=cfg['endpoints'][name.rsplit('_',1)[1]]['sha256'],
                        policy_generations=len(inner.trace),camera_receipts=receipts,provenance=proof,
                        teacher_action_queries=0,optimizer_updates=0)
                    common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row)
                    bound_release(backend);backend=None
                    progress(run,'G1 noise removal',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                    if pause_after==len(rows):common.write_json(run/'STOP',{'reason':'native committed-unit pause'})
                    budget.tick()
                if inner is not None:inner.close();inner=None
        effects,reading=decide(cfg,rows)
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':len(rows),'rows':rows,
            'effects':effects,'reading':reading,
            'attempted_calls':common.read_json(run/'CALLS.json')['attempted'],'optimizer_updates':0,'teacher_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if inner is not None:inner.close()
        if backend is not None:bound_release(backend)
        previous=common.read_json(run/'GPU_RECEIPTS.json') if (run/'GPU_RECEIPTS.json').exists() else []
        common.write_json(run/'GPU_RECEIPTS.json',previous+identities)
        budget.account()
