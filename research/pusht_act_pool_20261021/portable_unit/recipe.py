"""Registered paired counts; no training or implicit seed substitution."""


def validate_model_recipe(experiment):
    e = experiment
    seeds = e['optimization_seeds']
    if (not isinstance(seeds, list) or len(seeds) not in (2, 3)
            or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('Two or three explicitly registered unique seeds required')
    if (e['dose_sizes'] != [24, 96] or e['updates_per_model'] != 5000
            or (e['micro_batch'], e['accumulation'], e['effective_batch']) != (4, 4, 16)):
        raise ValueError('Registered doses, endpoint or effective batch differ')
    order = e['model_order']
    expected = {(dose, seed) for seed in seeds for dose in (24, 96)}
    count = len(expected)
    if (len(order) != count or len({v['id'] for v in order}) != count
            or {(v['dose'], v['seed']) for v in order} != expected):
        raise ValueError('Incomplete or duplicate registered model inventory')
    for offset, seed in enumerate(seeds):
        pair = order[2*offset:2*offset+2]
        if any(v['seed'] != seed for v in pair) or {v['dose'] for v in pair} != {24, 96}:
            raise ValueError('Model order must preserve adjacent same-seed dose pairs')
    roots = e['evaluation_root_ids']
    if (len(roots) != 48 or len(set(roots)) != 48
            or any(type(root) is not int for root in roots)):
        raise ValueError('Exactly 48 distinct registered evaluation roots required')
    return dict(model_count=count, optimizer_updates=count*e['updates_per_model'],
                sampled_windows=count*e['updates_per_model']*e['effective_batch'],
                paired_evaluation_episodes=count*len(roots)*2,
                optimization_seeds=list(seeds))
