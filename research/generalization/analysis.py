"""Paired cohort-level descriptive effects; optimizer/condition rows are never extra cohorts."""
import math
import random
import statistics


def summarize(rows, cohorts, optimizer_seeds, conditions, baseline, candidate,
              bootstrap_seed=20260922, replicates=5000, min_cohorts=6, expected_resets=None):
    if baseline == candidate or len(cohorts) != len(set(cohorts)) or not cohorts:
        raise ValueError('distinct methods and independent cohort IDs required')
    if len(optimizer_seeds) != len(set(optimizer_seeds)) or not optimizer_seeds:
        raise ValueError('optimizer seeds must be nonempty and unique')
    if len(conditions) != len(set(conditions)) or not conditions:
        raise ValueError('condition IDs must be nonempty and unique')
    if type(replicates) is not int or replicates < 100 or min_cohorts < 2:
        raise ValueError('invalid bootstrap specification')
    expected = {(c,s,m,k) for c in cohorts for s in optimizer_seeds
                for m in (baseline,candidate) for k in conditions}
    groups = {}
    for row in rows:
        identity = row['cohort'],row['optimizer_seed'],row['method'],row['condition']
        if identity not in expected:
            raise ValueError('unregistered cohort/model/condition')
        seed=row['reset_seed']
        if type(seed) is not int or type(row['valid']) is not bool or type(row['success']) is not bool:
            raise ValueError('typed episode outcomes required')
        if seed in groups.setdefault(identity,{}):
            raise ValueError('duplicate episode key')
        groups[identity][seed]=row
    if set(groups) != expected:
        raise ValueError('incomplete crossed design; do not silently drop cells')
    if expected_resets is not None and any(set(group)!=set(expected_resets) for group in groups.values()):
        raise ValueError('observed resets do not cover the registered reset set')
    effects=[];details=[]
    for cohort in cohorts:
        per_optimizer=[]
        for optimizer in optimizer_seeds:
            per_condition=[]
            for condition in conditions:
                a=groups[cohort,optimizer,baseline,condition]
                b=groups[cohort,optimizer,candidate,condition]
                if a.keys()!=b.keys():
                    raise ValueError('paired methods have different attempted reset membership')
                keys=[k for k in a if a[k]['valid'] and b[k]['valid']]
                if not keys:
                    raise ValueError('paired denominator is empty')
                difference=sum(int(b[k]['success'])-int(a[k]['success']) for k in keys)/len(keys)
                details.append({'cohort':cohort,'optimizer_seed':optimizer,'condition':condition,
                                'pairs':len(keys),'difference':difference})
                per_condition.append(difference)
            per_optimizer.append(statistics.mean(per_condition))
        effects.append({'cohort':cohort,'difference':statistics.mean(per_optimizer)})
    values=[row['difference'] for row in effects]
    interval=None
    if len(values)>=min_cohorts:
        rng=random.Random(bootstrap_seed)
        samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(replicates))
        interval=[samples[int(.025*(replicates-1))],samples[int(.975*(replicates-1))]]
    return {'schema':'generalization-cohort-summary-v1','research_track':'L1',
            'registered_reset_set_checked':expected_resets is not None,'cohorts':effects,'details':details,
            'independent_units':len(values),'mean_difference':statistics.mean(values),
            'sample_sd':statistics.stdev(values) if len(values)>1 else None,
            'cohort_bootstrap_interval':interval,'bootstrap_seed':bootstrap_seed,
            'bootstrap_replicates':replicates if interval else 0,
            'evidence_level':'DESCRIPTIVE_PILOT' if interval is None else 'APPROXIMATE_COHORT_SENSITIVITY',
            'method_effectiveness_established':False,'novelty_established':False,
            'limits':'Cohort labels require independent-collection evidence. Bootstrap is approximate; no automatic significance or novelty verdict.'}
