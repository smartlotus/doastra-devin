"""Recompute supplied diffusion summaries only; no model/simulator imports."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import math
import statistics
import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE/'diffusion_behavior.csv').open(encoding='utf-8')))
assert len(rows) == 1184
groups = defaultdict(dict)
for r in rows:
    key = int(r['updates']), int(r['seed'])
    reset = int(r['reset'])
    assert reset not in groups[key]
    groups[key][reset] = r
assert len(groups) == 8 and all(len(x)==148 for x in groups.values())
effects=[]
for seed in range(4301,4305):
    a,b=groups[1000,seed],groups[4000,seed]
    assert a.keys()==b.keys()
    assert set(a)==set(range(86000,86150))-{86037,86105}
    keys=sorted(a)
    x=np.array([a[k]['success']=='True' for k in keys],dtype=int)
    y=np.array([b[k]['success']=='True' for k in keys],dtype=int)
    gain=int(np.sum((y==1)&(x==0)));loss=int(np.sum((x==1)&(y==0)))
    n=gain+loss
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n) if n else 1.
    counts=np.array([[sum(int(b[k]['success']=='True')-int(a[k]['success']=='True')
                          for k in keys if (k-86000)//10==i),
                       sum((k-86000)//10==i for k in keys)] for i in range(15)])
    rng=np.random.default_rng(20261031+seed)
    draw=counts[rng.integers(0,15,(20000,15))].sum(axis=1)
    interval=np.quantile(100*draw[:,0]/draw[:,1],[.025,.975]).tolist()
    effects.append(dict(seed=seed,short_success=int(x.sum()),long_success=int(y.sum()),valid=len(keys),
                        gain=gain,loss=loss,difference_pp=100*float((y-x).mean()),p=p,
                        batch_bootstrap_95_pp=interval))
last=0
for rank,i in enumerate(sorted(range(4),key=lambda i:effects[i]['p'])):
    last=max(last,min(1.,effects[i]['p']*(4-rank)));effects[i]['holm_p']=last
behavior=[]
for updates in [1000,4000]:
    part=[r for r in rows if int(r['updates'])==updates]
    behavior.append(dict(updates=updates,valid=len(part),successes=sum(r['success']=='True' for r in part),
                         categories=dict(Counter(r['failure_category'] for r in part)),
                         position_ever=sum(r['position_ever']=='True' for r in part),
                         yaw_ever=sum(r['yaw_ever']=='True' for r in part),
                         failure_timeout_count=sum(r['success']!='True' and r['timeout']=='True' for r in part)))
out=dict(contrasts=effects,behavior=behavior,
         mean_difference_pp=statistics.mean(x['difference_pp'] for x in effects),
         seed_difference_sd_pp=statistics.stdev(x['difference_pp'] for x in effects),
         scope='Supplied valid summaries and 15 original consecutive ten-reset batch groups; '
               'exact paired reference tests assume independent pairs. Batch bootstrap preserves within-batch '
               'dependence and assumes batches can be resampled. No raw trace, model, pretraining '
               'or simulator reconstruction.')
(HERE/'reproduced_diffusion.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'valid':len(rows),'short_success':behavior[0]['successes'],
                  'long_success':behavior[1]['successes'],'mean_gain_pp':out['mean_difference_pp']}))
