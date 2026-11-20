"""Standalone anonymous review-data statistics. No repository/model/network access.

Run inside the extracted review package: python reproduce_statistics.py
Requires NumPy. Reset intervals condition on the fixed published endpoints.
"""
from pathlib import Path
import csv
import json
import math
import numpy as np


def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [c-r,c+r]


def contrast(reference,candidate):
    keys=sorted(reference)
    if keys!=sorted(candidate):raise ValueError('unpaired reset sets')
    d=np.array([candidate[k]-reference[k] for k in keys]);wins=int((d>0).sum());losses=int((d<0).sum());n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    rng=np.random.default_rng(7301);draws=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)*100
    return {'difference_pp':float(d.mean()*100),'wins':wins,'losses':losses,
            'pointwise_paired_bootstrap_95_pp':np.percentile(draws,[2.5,97.5]).tolist(),'exact_mcnemar_p':p}


def main():
    folder=Path(__file__).resolve().parent;data={}
    with (folder/'outcomes.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            model=row['model'];seed=int(row['reset_seed']);success=int(row['success'])
            if seed in data.setdefault(model,{}):raise ValueError('duplicate outcome')
            data[model][seed]=success
    if any(len(v)!=100 for v in data.values()):raise ValueError('complete100-state models required')
    summary={k:{'successes':sum(v.values()),'n':len(v),'wilson95':wilson(sum(v.values()),len(v))} for k,v in data.items()}
    comparisons={}
    families={}
    for seed in (6101,6102):
        comparisons[f'fte_{seed}_minus_teacher']=contrast(data['teacher'],data[f'fte_{seed}'])
        for name in ('imagenet_frozen','imagenet_finetuned'):
            k=f'fte_{seed}_minus_{name}_{seed}';comparisons[k]=contrast(data[f'{name}_{seed}'],data[f'fte_{seed}']);families.setdefault('original_four_bc',[]).append(k)
    for name in ('teacher','fte_6101','fte_6102'):
        k='ddim25_minus_'+name;comparisons[k]=contrast(data[name],data['ddim25']);families.setdefault('later_three_sampler',[]).append(k)
    for seed in (6101,6102):
        for name in (f'fte_{seed}',f'imagenet_frozen_{seed}'):
            k=f'r3m_{seed}_minus_'+name;comparisons[k]=contrast(data[name],data[f'r3m_{seed}']);families.setdefault('later_four_robot_prior',[]).append(k)
    for family,keys in families.items():
        previous=0
        for i,k in enumerate(sorted(keys,key=lambda k:comparisons[k]['exact_mcnemar_p'])):
            previous=max(previous,min(1.,(len(keys)-i)*comparisons[k]['exact_mcnemar_p']));comparisons[k]['holm_family']=family;comparisons[k]['holm_p']=previous
    costs=json.loads((folder/'cost_samples.json').read_text())
    cost_metrics={name:{'p50_ms':float(np.median(c['warm_ms'])),'p95_ms':float(np.percentile(c['warm_ms'],95)),'parameters':c['parameters']} for name,c in costs.items()}
    result={'summary':summary,'contrasts':comparisons,'costs':cost_metrics,
            'scope':'paired reset inference conditional on fixed endpoints; later retained-pool studies are not independent confirmation'}
    (folder/'reproduced_statistics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],indent=2));print('All reported contrasts/cost quantiles written to reproduced_statistics.json')
    return result


if __name__=='__main__':main()
