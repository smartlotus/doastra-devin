from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.fte_followup.recovery_validation import physical_initial_state,paired_effect
from research.p1_closeout.evaluation import summarize
from research.p1_closeout.runtime import Budget
from research.g2_diagnostic import runner
from research.g2_revalidation import worker as observed
from . import config


def finish(cfg,run,rows):
    seed=cfg['diagnostic']['train_seeds'][0];arms=cfg['diagnostic']['arms'];count=cfg['diagnostic']['states']
    groups={arm:rows[f'{seed}|{arm}'] for arm in arms}
    for arm,values in groups.items():
        if len(values)!=count:raise ValueError('feedback cell incomplete')
        for row in values:
            saved=runner.verified_unit(run,f'{seed}|{arm}|{row["reset_seed"]}',cfg)
            if not saved or saved[0]!=row:raise ValueError('feedback raw receipt mismatch')
            expected=cfg['diagnostic']['registered_initial_hashes'][str(row['reset_seed'])]
            if row['initial_state_sha256']!=expected:raise ValueError('fresh physical pairing mismatch')
    h1=paired_effect(groups['baseline_h6'],groups['baseline_h1'])
    noise=runner.clustered_effect([groups['baseline_h6']],[groups[a] for a in arms if not a.startswith('baseline')])
    model={'summary':{a:summarize(g) for a,g in groups.items()},'feedback_h1_minus_h6':h1,'noise_mean_minus_h6':noise,
           'draws_vs_h6':{a:paired_effect(groups['baseline_h6'],g) for a,g in groups.items() if not a.startswith('baseline')},
           'instrumented_cost':{a:{'mean_policy_calls':float(np.mean([r['generations'] for r in g])),
                                 'mean_episode_wall_s':float(np.mean([r['wall_s'] for r in g])),
                                 'scope':'instrumented rollout including logging; not robot-loop frequency or pure model latency'} for a,g in groups.items()}}
    return {'status':'COMPLETE','contract_digest':cfg['digest'],'models':{str(seed):model},'total_episodes':len(arms)*count,
            'method_admitted':False,'independent_confirmation':False,'new_training_executed':False}


def execute(cfg,run,seed):
    original_execute=runner.execute;original_finish=runner.finish;original_trajectory=rollout.trajectory
    previous_config=observed.config
    observed.config=config
    def fresh_execute(ignored,run,*,backend_factory,server_factory):
        meter=Budget(run,cfg['revalidation']['budget_per_model_hours'])
        backend=backend_factory('cuda');path=config.RUN/'RESETS_MATERIALIZED.json'
        if path.exists():payload=common.read_json(path)
        else:
            class ResetBudgetGuard:
                def __getattr__(self,name):return getattr(backend,name)
                def reset(self,*args,**kwargs):
                    meter.tick();return backend.reset(*args,**kwargs)
            payload=rollout.materialize_dev_resets(ResetBudgetGuard(),count=20,base_seed=config.BASE,max_probe=500)
            for entry in payload['resets']:
                backend.reset(common.condition_for_cell('home'),entry['seed'])
                entry['initial_state_sha256']=physical_initial_state(backend)[0]
                meter.tick()
            common.write_json(path,payload)
        effective=config.effective_cfg(cfg,payload);job=config.model_cfg(effective,seed)
        meter.tick()
        return original_execute(job,run,backend_factory=backend_factory,server_factory=server_factory)
    def feedback_trajectory(backend,probe,**kwargs):
        kwargs['mode']='h1' if probe.arm=='baseline_h1' else 'h6'
        return original_trajectory(backend,probe,**kwargs)
    runner.execute=fresh_execute;runner.finish=finish;rollout.trajectory=feedback_trajectory
    try:return observed.execute(cfg,Path(run),seed)
    finally:
        runner.execute=original_execute;runner.finish=original_finish;rollout.trajectory=original_trajectory;observed.config=previous_config
