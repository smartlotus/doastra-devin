from copy import deepcopy
import numpy as np
import torch
from research.matched_terminal.training import initialize
from research.masked_terminal_v2.training import _masked_smooth_l1
from research.late_supervision.training import Samplers,state_digest

def test_all_ones_equivalent_and_invalid_lane_zero_gradient():
    torch.manual_seed(3);pred=torch.randn(4,6,2,requires_grad=True);target=torch.randn_like(pred);mask=torch.ones_like(pred)
    ordinary=torch.nn.functional.smooth_l1_loss(pred,target,beta=.02)
    assert torch.allclose(_masked_smooth_l1(pred,target,mask,.02),ordinary,atol=1e-7)
    mask[-1,5]=0
    loss=_masked_smooth_l1(pred,target,mask,.02);loss.backward()
    assert torch.all(pred.grad[-1,5]==0)
    changed=target.clone();changed[-1,5]+=1000
    assert torch.equal(_masked_smooth_l1(pred,changed,mask,.02),loss)

def test_per_context_normalization_not_global_coordinate_average():
    pred=torch.zeros(2,6,2);target=torch.stack([torch.ones(6,2),torch.full((6,2),2.)]);mask=torch.ones_like(pred);mask[1,5]=0
    assert torch.allclose(_masked_smooth_l1(pred,target,mask,.02),torch.tensor(1.49))

def test_restore_source_sampler_and_do_not_alias_optimizer():
    head=torch.nn.Linear(2,2);opt=torch.optim.AdamW(head.parameters());head(torch.ones(1,2)).sum().backward();opt.step()
    cursor=np.random.default_rng(44);cursor.integers(100,size=123)
    source={'head':deepcopy(head.state_dict()),'optimizer':deepcopy(opt.state_dict()),
        'python_rng':__import__('random').getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':[],
        'sampler_rng':deepcopy(cursor.bit_generator.state)}
    before=state_digest(source['optimizer']);rng=Samplers(44,100000)
    initialize(source,head,opt,rng,torch)
    assert np.array_equal(rng.original.integers(100,size=10),cursor.integers(100,size=10))
    opt.zero_grad();head(torch.ones(1,2)).sum().backward();opt.step()
    assert state_digest(source['optimizer'])==before
