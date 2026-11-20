"""Root-clustered paired development effect; no episode-independence fiction."""
import numpy as np


def analyse(rows,c):
    roots=c['dev_roots'];seeds=(7101,7102);cells=('home','target_x_p030');sizes=(24,48)
    expected={(root,seed,cell,size) for root in roots for seed in seeds for cell in cells for size in sizes}
    values={};pairs={}
    for row in rows:
        size=int(row['source_id'].removeprefix('NEW'))
        key=(row['root'],row['seed'],row['condition'],size)
        if key in values or key not in expected:raise ValueError('Duplicate/unregistered evaluation unit')
        if not row['valid'] or row.get('initial_success'):raise ValueError('All96valid required; no replacement/reduced denominator')
        pair=(row['root'],row['condition']);identity=row['initial_fingerprint']
        if pair in pairs and pairs[pair]!=identity:raise ValueError('Full paired initial/goal identity differs')
        pairs[pair]=identity;values[key]=float(row['success'])
    if set(values)!=expected or len(roots)!=12:raise ValueError('Complete96units/12rootclustersrequired')
    delta=np.array([[[values[(r,s,cell,48)]-values[(r,s,cell,24)] for cell in cells] for s in seeds] for r in roots])
    per_seed=delta.mean(0)*100;effect=delta.mean((0,1))*100
    rng=np.random.default_rng(c['statistics']['bootstrap_seed'])
    indices=rng.integers(0,len(roots),size=(c['statistics']['bootstrap_repeats'],len(roots)))
    bootstrap=delta[indices].mean((1,2))*100
    intervals=np.percentile(bootstrap,[2.5,97.5],axis=0).T
    point=bool(effect[1]>=10-1e-10 and np.all(per_seed[:,1]>0) and effect[0]>=-5-1e-10 and np.all(per_seed[:,0]>=-5-1e-10))
    status='NO_QUALIFIED_DATA_SCALE_GAIN'
    if point:status='DEVELOPMENT_DIRECTION_UNCERTAIN' if intervals[1,0]<=0 else 'QUALIFIED_DEVELOPMENT_DATA_SCALE_GAIN'
    rates={str(size):{str(seed):{cell:dict(successes=int(sum(values[(r,seed,cell,size)] for r in roots)),denominator=len(roots)) for cell in cells} for seed in seeds} for size in sizes}
    return dict(status=status,point_gate_pass=point,independent_confirmation=False,new_method_validated=False,
        registered_units=96,independent_root_clusters=12,per_model_rates=rates,
        seed_difference_pp={str(seed):dict(zip(cells,map(float,per_seed[i]))) for i,seed in enumerate(seeds)},
        mean_difference_pp=dict(zip(cells,map(float,effect))),CI95_pp={cell:list(map(float,intervals[i])) for i,cell in enumerate(cells)},
        bootstrap=dict(repeats=c['statistics']['bootstrap_repeats'],seed=c['statistics']['bootstrap_seed'],unit='rootcluster;preserveseedandconditionassociation'),
        scope='Same two trained target conditions, fresh development initial states; not unseen-condition OOD, P4 or method novelty')
