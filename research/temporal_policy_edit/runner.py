from research.local_policy_edit_fresh import runner as original
from .model import Server


def decide(cfg,rows):
    lookup={(r['model'],r['reset_seed']):r for r in rows};pairs=[];per_head={}
    for seed in cfg['seeds']:
        wins=losses=0
        for reset in cfg['resets']:
            sid=reset['seed'];c=lookup[(f'stateless_{seed}',sid)];s=lookup[(f'sequence_{seed}',sid)]
            wins+=int(s['success'] and not c['success']);losses+=int(c['success'] and not s['success'])
            pairs.append({'seed':seed,'reset_seed':sid,'stateless_success':c['success'],'sequence_success':s['success'],
                          'stateless_steps':c['steps'],'sequence_steps':s['steps']})
        per_head[str(seed)]={'sequence_only_successes':wins,'stateless_only_successes':losses}
    signal=all(v['sequence_only_successes']>=1 and v['stateless_only_successes']==0 for v in per_head.values())
    return {'reading':'temporal_suffix_development_signal' if signal else 'temporal_suffix_not_established','per_head':per_head,'pairs':pairs,
            'scope':'selected developmental pool;descriptive mechanism comparison,no independent generalization or novelty'}


def execute(cfg,run,**kw):
    # Adapt the unchanged full-reset runner only within this task process.
    original.EditServer=Server;original.decide=decide
    return original.execute(cfg,run,**kw)
