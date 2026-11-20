"""Tiny loss-only autograd checks inside the frozen cloud environment; no fake network."""
def check():
    import torch
    from .core import losses
    p=torch.linspace(-.5,.7,128).reshape(4,16,2).requires_grad_()
    q=torch.zeros_like(p);a=torch.ones_like(p)*.13
    mask=torch.arange(16)[None,:]>=torch.tensor([16,16,2,1])[:,None]
    total,bc,pair=losses(p,q,a,mask,0.)
    g0=torch.autograd.grad(total,p,retain_graph=True)[0]
    gb=torch.autograd.grad(bc,p,retain_graph=True)[0]
    assert total is bc and torch.equal(g0,gb)
    mixed,_,_=losses(p,q,a,mask,.1)
    gm=torch.autograd.grad(mixed,p)[0]
    assert torch.isfinite(gm).all() and torch.count_nonzero(gm)>0
    assert not torch.count_nonzero(gm[mask])
    changed=a.clone();changed[mask]=1e20
    other,_,_=losses(p,q,changed,mask,.1)
    assert torch.equal(mixed,other)
    return dict(status='LOSS_TENSOR_AUTOGRAD_PASS',network_forward=0,optimizer_updates=0,
        lambda0_exact_prediction_gradient=True,tail_masked=True,real_ACT_gradient='SEPARATE_DRIVER_REQUIRED')


if __name__=='__main__':
    import json
    print(json.dumps(check()))
