"""One fixed objective factor; stage admission consumes immutable G2 evidence."""
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import long_term
from research.fte_followup.recovery_validation import paired_effect
from .config import RUNS,evidence,bind_upstream,normalized_weights


def admission(cfg,run):
    source=RUNS['g2_mechanism']/'RESULT.json';bound=evidence(source)
    bind_upstream(run,[source])
    gate=bound['result']['gate']
    if not gate['method_admitted']:
        common.write_json(Path(run)/'RESULT.json',{'status':'CONDITION_NOT_MET','training_executed':False,
            'reason':'G2 did not resolve a consistent sensitive direction at both seeds','upstream_sha256':bound['sha256']})
        return None
    return normalized_weights(gate['sensitive_axis'],2,cfg['suite']['g3']['weight'])


def train(cfg,run,seed,arm,weights):
    return long_term.cached_train(cfg,run,seed,generative=False,weights=(1.,1.) if arm=='uniform' else weights)


def evaluate(cfg,root_run,run):
    root_run=Path(root_run);models={}
    for seed in cfg['suite']['g3']['seeds']:
        for arm in ('uniform','weighted'):
            target=root_run/f'{arm}_{seed}'
            if not (target/'RESULT.json').exists():raise ValueError('weighted/uniform endpoint missing')
            models[f'{arm}_{seed}']=lambda p=target:long_term.CachedHeadServer(cfg,p)
    result=long_term.head_evaluation(cfg,run,models,base=cfg['suite']['g3']['eval_base'],count=cfg['suite']['g3']['states'])
    if result:
        result['paired']={str(seed):paired_effect(result['rows'][f'uniform_{seed}'],result['rows'][f'weighted_{seed}']) for seed in cfg['suite']['g3']['seeds']}
        result['transfer_admitted']=all(p['paired_bootstrap_95_percent_interval_pp'][0]>0 for p in result['paired'].values())
        result['single_changed_training_factor']='normalized action-coordinate loss weights only'
        common.write_json(Path(run)/'RESULT.json',result)
    return result


def finish(cfg,run):
    run=Path(run);result=common.read_json(run/'evaluation/RESULT.json')
    result['upstream_binding']=common.read_json(run/'UPSTREAM_BINDING.json')
    result['independent_confirmation']=False;result['novelty_established']=False
    common.write_json(run/'RESULT.json',result)
    (run/'RESULT_REPORT.md').write_text('# Coordinate-weighted objective: fixed development comparison\n\n'+
        str(result['paired'])+'\n\nOnly the loss weights changed. A positive reset interval at both fixed seeds is the working transfer admission, not a population claim over training randomness.\n',encoding='utf-8')
    return result
