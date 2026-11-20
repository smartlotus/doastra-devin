"""Paired root-cluster contrasts; never treat384 episodes as independent."""
import random
from .design import matrix


def contrasts(rows):
    expected={u['id']:u for u in matrix()};values={};initial={}
    for row in rows:
        key=row['id']
        if key not in expected or key in values:raise ValueError('Foreign or duplicate episode')
        if any(row.get(k)!=v for k,v in expected[key].items()):raise ValueError('Episode identity differs')
        if row.get('status') not in ('SUCCESS','FAILURE') or type(row.get('success')) is not bool:
            raise ValueError('Incomplete/invalid384 denominator: preserve evidence, no inference')
        if row['success']!=(row['status']=='SUCCESS'):raise ValueError('Outcome differs')
        pair=(row['root'],row['condition'])
        fingerprints=(row.get('initial_sha256'),row.get('initial_pixels_sha256'))
        if any(not isinstance(s,str) or len(s)!=64 for s in fingerprints):raise ValueError('Paired initial evidence required')
        if pair in initial and initial[pair]!=fingerprints:raise ValueError('Initial state or pixels differ within pair')
        initial[pair]=fingerprints;values[key]=int(row['success'])
    if set(values)!=set(expected):raise ValueError('All384 outcomes required for confirmatory summary')
    roots=sorted({u['root'] for u in expected.values()});vectors=[]
    for root in roots:
        delta={condition:sum(values[f'{root}/{condition}/96_{seed}']-values[f'{root}/{condition}/24_{seed}']
                             for seed in (7101,7102))/2 for condition in ('home','target_x_p030')}
        vectors.append((delta['target_x_p030'],delta['home'],delta['target_x_p030']-delta['home']))
    rng=random.Random(2036103299);samples=[[],[],[]]
    for _ in range(10000):
        drawn=[vectors[rng.randrange(48)] for _ in range(48)]
        for k in range(3):samples[k].append(sum(v[k] for v in drawn)/48)
    def quantile(values,p):
        values=sorted(values);x=(len(values)-1)*p;i=int(x)
        return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)
    return dict(episode_denominator=384,independent_roots=48,training_seeds=2,
        contrasts={name:dict(mean=sum(v[k] for v in vectors)/48,
            percentile95=[quantile(samples[k],.025),quantile(samples[k],.975)])
            for k,name in enumerate(('shift_96_minus24','home_96_minus24','shift_minus_home_dose_effect'))},
        interpretation='Conditional on two registered training seeds; entire paired roots resampled')
