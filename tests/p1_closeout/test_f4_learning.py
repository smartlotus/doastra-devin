import pytest
import torch
from research.f4_learning.loss import aligned_predictions,losses,ensemble_weights
from research.f4_learning.dense_cache import legal_targets,group_anchors

def test_dense_groups_have_complete_context_and_future_labels():
    assert legal_targets(20)==[5,6,7,8,9,10,11,12,13,14]
    assert group_anchors(11)==[6,7,8,9,10,11]
    assert legal_targets(11)==[5]

def test_execution_target_uses_common_physical_time_not_context_zero():
    pred=torch.zeros((1,6,6,2))
    for context in range(6): pred[0,context,5-context]=float(context+1)
    selected=aligned_predictions(pred)
    assert selected.reshape(-1).tolist()==[1.,1.,2.,2.,3.,3.,4.,4.,5.,5.,6.,6.]
    label=torch.zeros_like(pred);label[:,5,0]=3.;label[:,5,1]=3.
    value=losses(pred,label,execution_lambda=1.)
    assert value['execution'].item()>0.5

def test_candidate_loss_is_not_constant_consistency_or_uniform_score():
    pred=torch.randn((2,6,6,2));label=torch.zeros_like(pred)
    control=losses(pred,label,execution_lambda=0.)
    candidate=losses(pred,label,execution_lambda=1.)
    assert candidate['total'].item()!=pytest.approx(control['total'].item())
    assert ensemble_weights('cpu',torch.float32).sum().item()==pytest.approx(1.)
    assert ensemble_weights('cpu',torch.float32)[0] < ensemble_weights('cpu',torch.float32)[-1]

def test_shape_and_nan_guards():
    with pytest.raises(ValueError):aligned_predictions(torch.zeros((2,6,5,2)))
    pred=torch.zeros((1,6,6,2));pred[0,0,0,0]=float('nan')
    assert not torch.isfinite(losses(pred,torch.zeros_like(pred))['total'])
