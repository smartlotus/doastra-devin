"""Portable numerical recalculation from the new scalar event records only."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json
import numpy as np
P=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((P/n).open(encoding='utf-8')))
tem=read('temporal_events.csv');ret=read('retained_events.csv');dif=read('diffusion_events.csv')
selected=[r for r in tem if r['study']!='F4'];valid=[r for r in selected if r['valid']=='1']
assert len(selected)==2020 and len(valid)==2016 and len(ret)==1000 and len(dif)==1184
total=len(valid)+len(ret)+len(dif);assert total==4200
groups=defaultdict(dict)
for r in valid:
    if r['study'] in ['F3','Step4']:groups[r['study'],r['model'],r['arm']][r['root']]=r
contrasts=[];lost_total=0;neither_total=0
for study in ['F3','Step4']:
    for model in ['6101','6102']:
        a=groups[study,model,'baseline_h6'];b=groups[study,model,'baseline_h1']
        keys=sorted(a);assert len(keys)==40 and a.keys()==b.keys()
        assert all(a[k]['initial_state_sha256']==b[k]['initial_state_sha256'] for k in keys)
        x=np.array([int(a[k]['joint_ever']) for k in keys]);y=np.array([int(b[k]['joint_ever']) for k in keys])
        assert all(a[k]['both_initially_unsatisfied']=='1' and b[k]['both_initially_unsatisfied']=='1' for k in keys)
        rng=np.random.default_rng(20261031);draw=rng.integers(0,40,(10000,40));ci=np.quantile(100*(y-x)[draw].mean(axis=1),[.025,.975]).tolist()
        lost=[k for k in keys if int(a[k]['joint_ever']) and not int(b[k]['joint_ever'])]
        c=Counter(b[k]['category'] for k in lost);lost_total+=len(lost);neither_total+=c['neither_reached']
        contrasts.append(dict(study=study,model=model,h6_success=int(x.sum()),h1_success=int(y.sum()),difference_pp=100*float((y-x).mean()),ci95_pp=ci,lost=len(lost),lost_categories=dict(c)))
assert lost_total==51 and neither_total==35
result=dict(valid_records=total,primary_episodes=480,contrasts=contrasts,lost_successes=lost_total,neither_among_lost=neither_total,
            scope='Supplied event-level numerical reproduction; original NPZ geometry audit is separate.')
(P/'REPRODUCED.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result))
