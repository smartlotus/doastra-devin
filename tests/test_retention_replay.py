"""CPU checks for equal correction exposure and identical random consumption."""
import numpy as np
import torch
from research import retention_replay as d

def materials():
    z=torch.arange(16*6*266,dtype=torch.float32).reshape(16,6,266);y=torch.zeros(16,6,6,2)
    def pool(value,n=24):
        return dict(z=torch.full((n,266),float(value)),labels=torch.full((n,6,2),float(value)),
            masks=torch.ones(n,6,2),reset_seeds=np.repeat(np.arange(n//8),8),groups=np.repeat(np.arange(n//8),8))
    return z,y,pool(1),pool(2),pool(3),pool(4),pool(5),pool(6,8),dict(train=dict(batch=64),feature_dim=266)

def test_dose_matched_pools_and_same_four_streams():
    z,y,old,angular,coupled,correction,ordinary,memory,cfg=materials()
    a=d.prior.SwappedSamplers(6102);b=d.prior.SwappedSamplers(6102)
    compose_a=d.make_composer(correction);compose_b=d.make_composer(correction)
    for _ in range(5):
        left=compose_a(z,y,old,angular,coupled,ordinary,a,cfg)
        right=compose_b(z,y,old,angular,coupled,memory,b,cfg)
        assert all(torch.equal(x[:384],q[:384]) for x,q in zip(left,right))
        assert int((left[0][384:,0]==4).sum())==int((right[0][384:,0]==4).sum())==48
        assert int((left[0][384:,0]==5).sum())==48 and int((right[0][384:,0]==6).sum())==48
    assert a.supplement_cursor==b.supplement_cursor==480
    assert d.prior.state_digest(a.state)==d.prior.state_digest(b.state)

def test_exact96_uniforms_and_full_permutation_are_consumed():
    z,y,old,angular,coupled,correction,ordinary,memory,cfg=materials();rng=d.prior.SwappedSamplers(6102)
    expected=np.random.default_rng(506101)
    for _ in range(6):
        d.make_composer(correction)(z,y,old,angular,coupled,memory,rng,cfg)
        expected.random(96);expected.permutation(96)
    assert d.prior.state_digest(expected.bit_generator.state)==d.prior.state_digest(rng.state['supplement'])

def test_parent_memory_excludes_partial_final_query():
    rows=d.parent_queries()
    assert len(rows)==8 and [v['step'] for v in rows]==list(range(870,918,6))
    assert all(v['raw']['prediction'].shape==(6,2) for v in rows)

def test_sampling_trace_records_actual_indices_and_original_context_identity():
    z,y,old,angular,coupled,correction,ordinary,memory,cfg=materials();traces=[]
    compose=d.make_composer(correction,lambda row,a:traces.append((row,a)))
    compose(z,y,old,angular,coupled,memory,d.prior.SwappedSamplers(6102),cfg)
    row,a=traces[0]
    assert len(row['original384_sha256'])==64 and len(row['original_four_before_sha256'])==64
    assert a['corrective_indices'].shape==a['anchor_indices'].shape==(48,)
    assert a['uniforms'].shape==a['permutation'].shape==(96,)
