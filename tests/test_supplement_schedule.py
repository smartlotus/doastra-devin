"""Single-stream intervention and checkpoint continuation on CPU tensors."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from research import supplement_schedule as d

def pools():
    z=torch.arange(16*6*266,dtype=torch.float32).reshape(16,6,266);y=torch.arange(16*6*12,dtype=torch.float32).reshape(16,6,6,2)
    def pool(offset):
        return dict(z=torch.arange(24*266,dtype=torch.float32).reshape(24,266)+offset,
            labels=torch.arange(24*12,dtype=torch.float32).reshape(24,6,2)+offset,
            masks=torch.ones(24,6,2),reset_seeds=np.repeat([11,12,13],8),groups=np.repeat([11,12,13],8))
    return z,y,pool(100),pool(200),pool(300),pool(400),dict(train=dict(batch=64),feature_dim=266)

@pytest.mark.parametrize('seed',[6101,6102])
def test_only_supplementary_draws_change(seed):
    original=d.training.SupplementSamplers(seed);swapped=d.SwappedSamplers(seed)
    assert d.state_digest(d.four_state(original))==d.state_digest(d.four_state(swapped))
    assert d.state_digest(original.state['supplement'])!=d.state_digest(swapped.state['supplement'])
    z,y,old,angular,coupled,pool,cfg=pools();different=False
    for _ in range(8):
        a=d.training.compose(z,y,old,angular,coupled,pool,original,cfg)
        b=d.training.compose(z,y,old,angular,coupled,pool,swapped,cfg)
        for x,q in zip(a,b):assert torch.equal(x[:384],q[:384])
        different |= not torch.equal(a[0][384:],b[0][384:])
    assert different and d.state_digest(d.four_state(original))==d.state_digest(d.four_state(swapped))
    assert original.supplement_cursor==swapped.supplement_cursor==8*96

def test_full_sampler_state_roundtrip_has_identical_next_batches():
    z,y,old,angular,coupled,pool,cfg=pools();rng=d.SwappedSamplers(6101)
    for _ in range(7):d.training.compose(z,y,old,angular,coupled,pool,rng,cfg)
    restored=d.SwappedSamplers(6101);restored.state=deepcopy(rng.state)
    for _ in range(4):
        left=d.training.compose(z,y,old,angular,coupled,pool,rng,cfg)
        right=d.training.compose(z,y,old,angular,coupled,pool,restored,cfg)
        assert all(torch.equal(a,b) for a,b in zip(left,right))
    assert d.state_digest(rng.state)==d.state_digest(restored.state)

def test_unknown_parent_seed_is_refused():
    with pytest.raises(ValueError):d.SwappedSamplers(6103)
