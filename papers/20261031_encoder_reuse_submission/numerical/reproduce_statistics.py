"""Standalone numerical reproduction for the completed stage-one data archive.

Requires Python/NumPy only. No model, simulator, network or repository access.
Each comparison is paired by reset and conditional on the fixed endpoints.
"""
from pathlib import Path
import csv,json,math
import numpy as np

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]

def paired(reference,candidate):
    keys=sorted(reference)
    if keys!=sorted(candidate):raise ValueError('unpaired reset sets')
    d=np.array([candidate[k]-reference[k] for k in keys])
    wins=int((d==1).sum());losses=int((d==-1).sum());m=wins+losses
    p=min(1.,2*sum(math.comb(m,i) for i in range(min(wins,losses)+1))/2**m) if m else 1.
    rng=np.random.default_rng(7301);samples=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)*100
    return {'pairs':len(keys),'wins':wins,'losses':losses,'difference_pp':float(d.mean()*100),
        'mcnemar_p':p,'paired_bootstrap_95_pp':np.percentile(samples,[2.5,97.5]).tolist()}

def contrast(reference,candidate):
    """Keep the separate fresh-study script's published output schema."""
    result=paired(reference,candidate)
    return {k:result[k] for k in ('difference_pp','wins','losses')} | {
        'pointwise_paired_bootstrap_95_pp':result['paired_bootstrap_95_pp'],
        'exact_mcnemar_p':result['mcnemar_p']}

def main():
    folder=Path(__file__).resolve().parent;data={}
    with (folder/'outcomes.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            name=row['model'];sid=int(row['reset_seed']);success=int(row['success'])
            if success not in (0,1) or sid in data.setdefault(name,{}):raise ValueError('invalid/duplicate outcome')
            data[name][sid]=success
    names={'teacher','hold','ddim25'}|{f'{arm}_{seed}' for seed in (6101,6102) for arm in ('fte','imagenet_frozen','imagenet_finetuned','r3m','untrained')}
    if set(data)!=names or any(len(v)!=100 for v in data.values()):raise ValueError('complete1300-outcome13-model membership required')
    if len({tuple(sorted(v)) for v in data.values()})!=1:raise ValueError('models do not share100 reset IDs')
    summary={k:{'successes':sum(v.values()),'n':100,'wilson_95':wilson(sum(v.values()),100)} for k,v in data.items()}
    contrasts={};families={}
    def add(reference,candidate,family=None):
        key=candidate+'_minus_'+reference;contrasts[key]=paired(data[reference],data[candidate])
        if family:families.setdefault(family,[]).append(key)
    for seed in (6101,6102):
        add('teacher',f'fte_{seed}')
        for arm in ('imagenet_frozen','imagenet_finetuned'):add(f'{arm}_{seed}',f'fte_{seed}','original_four_bc')
        for arm in ('fte','imagenet_frozen'):add(f'{arm}_{seed}',f'r3m_{seed}','later_four_robot_prior')
        add(f'untrained_{seed}',f'fte_{seed}','later_two_encoder_control')
    for arm in ('teacher','fte_6101','fte_6102'):add(arm,'ddim25','later_three_sampler')
    for family,keys in families.items():
        previous=0.
        for i,key in enumerate(sorted(keys,key=lambda k:contrasts[k]['mcnemar_p'])):
            previous=max(previous,min(1.,(len(keys)-i)*contrasts[key]['mcnemar_p']))
            contrasts[key].update(holm_family=family,holm_p=previous)
    costs=json.loads((folder/'cost_samples.json').read_text(encoding='utf-8'))
    if set(costs)!=names-{f'untrained_{s}' for s in (6101,6102)}:raise ValueError('only the11 measured cost records are permitted')
    cost_metrics={}
    for name,record in costs.items():
        if len(record['warm_ms'])!=100 or not np.isfinite(record['warm_ms']).all():raise ValueError('timing membership/finite values')
        cost_metrics[name]={'p50_ms':float(np.median(record['warm_ms'])),'p95_ms':float(np.percentile(record['warm_ms'],95)),'parameters':record['parameters']}
    # Recalculate historical corrective fitting from supplied physical arrays.
    with np.load(folder/'correction_predictions.npz',allow_pickle=False) as a:
        if a['labels'].shape!=(52,6,2):raise ValueError('52 proposed six-target correction labels required')
        correction={arm:float(np.mean(np.abs(a[arm].astype(np.float64)-a['labels'].astype(np.float64)))*1000)
                    for arm in ('teacher_only_continuation','student_state_correction')}
    encoder_supported=all(contrasts[f'fte_{s}_minus_untrained_{s}']['paired_bootstrap_95_pp'][0]>0 for s in (6101,6102))
    result={'summary':summary,'contrasts':contrasts,'costs':cost_metrics,'correction_mae_mm':correction,
        'encoder_control_reading':'trained_weights_supported_at_fixed_comparator' if encoder_supported else 'trained_weight_attribution_unresolved_or_weakened',
        'scope':'1300 episodes/13 policy instances on100 retained resets;15 paired contrasts with separate Holm families;11 measured timings;proposed correction labels are not executed recovery demonstrations;not independent confirmation'}
    (folder/'reproduced_statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'models':len(data),'outcomes':1300,'contrasts':len(contrasts),'cost_records':len(costs),'encoder_control_reading':result['encoder_control_reading']},indent=2))
    return result

if __name__=='__main__':main()
