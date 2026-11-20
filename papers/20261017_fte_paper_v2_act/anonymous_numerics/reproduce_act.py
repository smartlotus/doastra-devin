"""Anonymous standalone ACT numerical reproduction: Python+NumPy, no repository."""
from pathlib import Path
import csv
import json
import math
import numpy as np


def load(path):
    data={}
    with path.open(newline='',encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            name=row['model'];sid=int(row['reset_seed']);value=int(row['success'])
            group=data.setdefault(name,{})
            if value not in (0,1) or sid in group:raise ValueError('Invalid or duplicate outcome')
            group[sid]=value
    return data


def paired(reference,candidate):
    ids=sorted(reference)
    if ids!=sorted(candidate) or len(ids)!=100:raise ValueError('Exact100paired roots required')
    d=np.array([candidate[k]-reference[k] for k in ids]);wins=int((d==1).sum());losses=int((d==-1).sum());n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    rng=np.random.default_rng(7301);boot=d[rng.integers(0,100,(10000,100))].mean(1)*100
    return dict(pairs=100,wins=wins,losses=losses,difference_pp=float(d.mean()*100),exact_mcnemar_p=p,
                pointwise_paired_bootstrap_95_pp=np.percentile(boot,[2.5,97.5]).tolist())


def main():
    here=Path(__file__).resolve().parent;old=load(here/'outcomes.csv');new=load(here/'ACT_OUTCOMES.csv')
    if len(old)!=13 or sum(map(len,old.values()))!=1300 or set(new)!={'act_7101','act_7102'}:
        raise ValueError('Required1300historical+200ACT outcome membership')
    contrasts={}
    for name,group in new.items():
        for baseline in ('fte_6101','fte_6102','ddim25'):
            contrasts[name+'_minus_'+baseline]=paired(old[baseline],group)
    previous=0.
    for i,key in enumerate(sorted(contrasts,key=lambda k:contrasts[k]['exact_mcnemar_p'])):
        previous=max(previous,min(1.,(6-i)*contrasts[key]['exact_mcnemar_p']))
        contrasts[key].update(holm_family='new_six_ACT_retained_contrasts',holm_p=previous)
    statistics=dict(summary={k:dict(successes=sum(v.values()),n=len(v)) for k,v in new.items()},contrasts=contrasts,
                   scope='Two fixed training seeds; inspected retained roots; not independent method confirmation')
    published=json.loads((here/'ACT_PAIRED_STATISTICS.json').read_text(encoding='utf8'))
    if statistics!=published:raise ValueError('Published ACT statistics differ from independent CSV recomputation')
    costs=json.loads((here/'ACT_SERVING_COSTS.json').read_text(encoding='utf8'))['profiles'];summary=[]
    if len(costs)!=4:raise ValueError('All four fresh processes required')
    for record in costs:
        values=np.asarray(record['warm_ms'],dtype=float)
        if len(values)!=100 or not np.isfinite(values).all() or record['serving_queries']!=111:raise ValueError('Complete serving query membership')
        for field,value in [('query_p50_ms',np.median(values)),('query_p95_ms',np.percentile(values,95))]:
            if not math.isclose(record[field],float(value),abs_tol=1e-12,rel_tol=0):raise ValueError('Profile timing quantile differs')
        if not math.isclose(record['amortized_per_executed_control_p50_ms'],float(np.median(values)/6),abs_tol=1e-12,rel_tol=0):raise ValueError('Per-control amortization differs')
        summary.append({k:record[k] for k in ('seed','repeat','query_p50_ms','query_p95_ms','peak_allocated_bytes','peak_reserved_bytes','deployed_parameters')})
    result=dict(status='PASS_ANONYMOUS_ACT_NUMERICAL_RECOMPUTATION',ACT_outcomes=200,historical_outcomes=1300,
                new_contrasts=6,new_Holm_families=1,fresh_profile_processes=4,serving_queries=444,
                statistics=statistics,profile_summary=summary,
                scope='Numerical CSV/profile reproduction only; does not execute training/physics/models or independently confirm method efficacy')
    (here/'reproduced_ACT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('statistics','profile_summary')}))
    return result


if __name__=='__main__':main()
