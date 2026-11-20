"""Bounded CPU checks: legal source labels, offset masking, source identity."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('audit019',HERE/'audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
p=a.read(a.OUT/'PLAN.json'); results=[]
for ref in p['projection_refs']:
    assert a.sha(a.ROOT/ref['path'])==ref['sha256']
for q in p['queries']:
    d=a.read(a.INDEX.parent/'projections'/(str(q['root'])+'.json'))
    assert q['t']==q['quarter']*(d['steps']-1)//4 < d['steps']
    assert q['labels_xy_m']==d['actions_xy'][q['t']:q['t']+16]
assert len({(q['root'],q['t']) for q in p['queries']})==96
results.append('96 unique legal anchors match exact original labels and projection SHA')
# A single real label must not count terminal repeats as supervised labels.
y=np.array([[1.,2.]])
m=a.metrics(np.zeros((16,2)),y,[1.,1.])
assert m['offset0']['valid_vectors']==1 and m['offset1_5']['mean_l2_mm'] is None
assert m['offset6_15']['valid_vectors']==0
results.append('one-label suffix excludes all padded offsets')
# Known error 3/4 mm must yield L2=5 mm, with unequal normalization explicit.
y=np.zeros((16,2)); pred=np.tile([.003,.004],(16,1))
m=a.metrics(pred,y,[.003,.008])
assert all(abs(v['mean_l2_mm']-5)<1e-10 and abs(v['normalized_l1']-.75)<1e-12 for v in m.values())
assert [v['valid_vectors'] for v in m.values()]==[1,5,10]
results.append('physical-mm and normalized scalar error denominators verified')
for bad in (np.zeros((15,2)),np.full((16,2),np.nan)):
    try:a.metrics(bad,y,[1.,1.])
    except ValueError:pass
    else:raise AssertionError('Invalid model output accepted')
results.append('wrong-shape and nonfinite predictions rejected')
value=dict(status='PASS_CPU_SCOPE_ONLY',checks=results,neural_calls=0,
           untested=['Real checkpoint forward','Qualified runtime','Provider lifecycle','run_loaded end-to-end'],
           source_sha256=a.sha(HERE/'audit.py'),plan_sha256=a.sha(a.OUT/'PLAN.json'))
a.save('CHECK.json',value)
print(json.dumps(value))
