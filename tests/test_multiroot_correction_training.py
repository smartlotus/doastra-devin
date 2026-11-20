from copy import deepcopy
import numpy as np
import pytest
from research.multiroot_correction import training,models

def test_original384_contexts_and_complete_sampler_state_match_between_arms():
    import torch
    z=torch.arange(3*6*266,dtype=torch.float32).reshape(3,6,266);y=torch.zeros(3,6,6,2)
    def pool(n,roots,value):
        masks=torch.ones(n,6,2);masks[-1,-1]=0
        return dict(z=torch.full((n,266),value),labels=torch.full((n,6,2),value),masks=masks,
                    reset_seeds=np.resize(np.asarray(roots),n))
    old=pool(13,[1],.1);angular=pool(104,[2,3],.2);coupled=pool(12,[3],.3)
    candidate=pool(21,list(range(6)),.7);candidate['groups']=candidate['reset_seeds']
    replay=pool(46,list(range(23)),.8);replay['groups']=replay['reset_seeds']
    cfg=dict(feature_dim=266,train=dict(batch=64));a=training.SupplementSamplers(6101);b=training.SupplementSamplers(6101)
    for _ in range(4):
        ca=training.compose(z,y,old,angular,coupled,candidate,a,cfg)
        co=training.compose(z,y,old,angular,coupled,replay,b,cfg)
        assert all(len(v)==480 for v in ca)
        for x,v in zip(ca,co):torch.testing.assert_close(x[:384],v[:384],rtol=0,atol=0)
    assert a.state==b.state and a.supplement_cursor==384

def test_supplement_rng_and_root_clock_roundtrip():
    r=training.SupplementSamplers(6102);r.supplement.random(10);r.supplement_cursor=192
    state=deepcopy(r.state);expected=r.supplement.random(96)
    r.state=state
    np.testing.assert_array_equal(r.supplement.random(96),expected)
    assert r.supplement_cursor==192
    del state['supplement_cursor']
    with pytest.raises(ValueError):r.state=state

def test_endpoint_adapter_distinguishes3600_source_and3800_final(monkeypatch):
    import torch
    saved=dict(step=200,optimizer=dict(state={0:dict(step=torch.tensor(3600.))}))
    monkeypatch.setattr(models.base,'load_checkpoint',lambda path:(saved,dict(sha256='pinned')))
    assert models.endpoint('unused','pinned',3600)[0] is saved
    with pytest.raises(ValueError):models.endpoint('unused','pinned',3800)
    with pytest.raises(ValueError):models.endpoint('unused','other',3600)


def test_tiny_cpu_checkpoint_restores_optimizer_all_rng_and_exposure_cursor(tmp_path,monkeypatch):
    import torch,random
    from research.baseline_stability import training as base
    from research.late_supervision.training import state_digest
    from types import SimpleNamespace
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    base.seed_all(6101,torch)
    head=torch.nn.Linear(3,2);opt=torch.optim.AdamW(head.parameters(),lr=.001)
    rng=training.SupplementSamplers(6101);budget=SimpleNamespace(state=dict(spent_seconds=1.))
    def update():
        rng.original.integers(7,size=10);rng.late.random(3);rng.angular.random(3);rng.coupled.random(3)
        rng.supplement.random(96);rng.supplement_cursor+=96
        x=torch.rand(4,3)+float(np.random.random())+random.random()
        opt.zero_grad();head(x).square().mean().backward();opt.step()
    update();base.save_checkpoint(tmp_path,head,opt,1,rng,'fixture',budget)
    saved,_=base.load_checkpoint(tmp_path)
    update();expected=state_digest(dict(head=head.state_dict(),optimizer=opt.state_dict(),sampler=rng.state,
        python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))
    assert base.restore(saved,head,opt,rng,'fixture',torch)==1
    update();actual=state_digest(dict(head=head.state_dict(),optimizer=opt.state_dict(),sampler=rng.state,
        python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))
    assert actual==expected and rng.supplement_cursor==192
