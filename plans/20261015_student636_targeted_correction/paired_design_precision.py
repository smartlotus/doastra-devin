"""Exact hypothetical paired-test power and zero-loss bounds; no new outcomes."""
from functools import lru_cache
from pathlib import Path
import json
import math


@lru_cache(None)
def mcnemar(m,k):
    return min(1.,2*sum(math.comb(m,j) for j in range(k+1))/2**m) if m else 1.


def power(n,win,loss):
    total=0.
    for w in range(n+1):
        for l in range(n-w+1):
            if w<=l or mcnemar(w+l,min(w,l))>.025:continue
            counts=(w,l,n-w-l);probs=(win,loss,1-win-loss)
            if any(k and p==0 for k,p in zip(counts,probs)):continue
            logp=math.lgamma(n+1)-sum(math.lgamma(k+1) for k in counts)
            logp+=sum(k*math.log(p) for k,p in zip(counts,probs) if k)
            total+=math.exp(logp)
    return total


def main():
    scenarios=[(.1,0.),(.2,0.),(.25,.05),(.3,.1)]
    rows=[]
    for n in (20,40,60,100,200):
        rows.append({'paired_resets_per_seed':n,'worst_normal_95_halfwidth_pp':1.96/math.sqrt(n)*100,
                     'per_seed_power_scenarios':[{'p_candidate_only':w,'p_control_only':l,
                         'true_difference_pp':(w-l)*100,'power_at_two_sided_alpha_0025':power(n,w,l)} for w,l in scenarios]})
    retention=[{'control_success_opportunities':n,'zero_observed_candidate_losses':0,
                'one_sided_exact_95_upper_damage_probability':1-.05**(1/n)} for n in (10,20,40,59,60,100)]
    result={'scope':'Design calculations only. Hypothetical probabilities are not estimated from the two trained Student636 states. No run, pool, budget or decision rule is authorized.',
            'test':'Per-seed exact two-sided McNemar rejection at alpha0.025 in the beneficial direction, a conservative first step for two-test Holm.',
            'limits':['No joint two-seed power is claimed: both endpoints share initial states and their dependence is unknown.',
                      'Normal halfwidth is a worst-variance approximation for paired {-1,0,+1} outcomes, not a guaranteed interval.',
                      'Retention denominators count Control-success opportunities; a fixed number of resets does not guarantee that denominator.',
                      'Observed positive paired-bootstrap lower bounds and this exact-test power are different criteria.'],
            'paired_scenarios':rows,'retention_zero_loss_bounds':retention}
    path=Path(__file__).with_name('PAIRED_DESIGN_PRECISION_20261015.json')
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({'status':'DESIGN_CALCULATIONS_ONLY','n20_power_10pp_no_losses':rows[0]['per_seed_power_scenarios'][0]['power_at_two_sided_alpha_0025'],
           'zero_losses_20_opportunities_upper_bound':retention[1]['one_sided_exact_95_upper_damage_probability']})


if __name__=='__main__':main()
