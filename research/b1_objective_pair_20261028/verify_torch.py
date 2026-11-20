"""Real CPU Torch hook/backward checks on the exact saved ACT loss body.

Tiny tensor-generating modules replace ACT architecture/images/encoder. This is
objective mechanics evidence, never a complete ACT forward or student query.
"""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.b1_objective_weight_20261028.objective import weighted_forward

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/project_status_20261028/b1_objective017'
SAVED=ROOT/'reports/project_status_20261028/b1_target_science015/evidence/sources/modeling_act.py'


def original_forward():
    raw=SAVED.read_bytes()
    if hashlib.sha256(raw).hexdigest()!='69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f':
        raise ValueError('Saved original ACT loss source differs')
    tree=ast.parse(raw)
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ACTPolicy')
    node=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    module=ast.fix_missing_locations(ast.Module(body=[deepcopy(node)],type_ignores=[]))
    ns={'torch':torch,'F':F,'Tensor':torch.Tensor,'ACTION':'action','OBS_IMAGES':'observation.images'}
    exec(compile(module,str(SAVED),'exec'),ns)
    return ns['forward'],hashlib.sha256(ast.dump(node).encode()).hexdigest()


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.prediction=nn.Parameter(torch.full((4,16,4),.7,dtype=torch.float64))
        self.mu=nn.Parameter(torch.full((4,2),.25,dtype=torch.float64))
        self.logvar=nn.Parameter(torch.full((4,2),-.15,dtype=torch.float64))
        self.calls=0;self.latent_draws=0;self.fail=False
    def forward(self,batch):
        self.calls+=1
        self.latent_draws+=1
        # One stochastic draw per model call exposes accidental resampling.
        sample=torch.randn(4,1,1,dtype=self.prediction.dtype)
        self.last_hat=self.prediction+.01*sample
        self.last_hat.retain_grad()
        if self.fail:raise RuntimeError('INJECTED_MODEL_EXCEPTION')
        return self.last_hat,(self.mu,self.logvar)


class TinyPolicy(nn.Module):
    def __init__(self,forward):
        super().__init__();self.model=TinyModel()
        self.config=SimpleNamespace(image_features=(),use_vae=True,kl_weight=10.)
        self.loss_body=forward;self.fail_after=False
    def forward(self,batch):
        result=self.loss_body(self,batch)
        self.original_return=result
        if self.fail_after:raise RuntimeError('INJECTED_POLICY_EXCEPTION')
        return result


def verify():
    torch.set_num_threads(2)
    body,body_sha=original_forward()
    raw=torch.zeros((4,16,4),dtype=torch.float64)
    raw[0,:8,0]=torch.tensor([-.2,.2,np.nextafter(.2,np.inf),np.nextafter(-.2,-np.inf),1.,-1.,.8,-.8],dtype=torch.float64)
    raw[1,0,:]=torch.tensor([.9,.8,.7,.6],dtype=torch.float64)
    pad=torch.zeros((4,16),dtype=torch.bool);pad[0,4:6]=True
    batch={'action':torch.full((4,16,4),-.3,dtype=torch.float64),'action_is_pad':pad}
    direct=TinyPolicy(body);one=TinyPolicy(body);four=TinyPolicy(body)
    for p in (one,four):p.load_state_dict(deepcopy(direct.state_dict()))
    def evaluate(policy,multiplier):
        torch.manual_seed(886101)
        before=torch.get_rng_state().clone()
        value=policy(batch) if multiplier is None else weighted_forward(policy,batch,raw,multiplier)
        after=torch.get_rng_state().clone()
        value[0].backward()
        return value,before,after
    a,_,rng_direct=evaluate(direct,None)
    b,_,rng_one=evaluate(one,1.)
    c,_,rng_four=evaluate(four,4.)
    assert b[0] is one.original_return[0] and b[1] is one.original_return[1]
    assert torch.equal(a[0],b[0])
    for x,y in zip(direct.parameters(),one.parameters()):assert torch.equal(x.grad,y.grad)
    assert torch.equal(rng_direct,rng_one) and torch.equal(rng_direct,rng_four)
    assert torch.equal(direct.model.last_hat,four.model.last_hat)
    selected=(raw[:,:,0].abs()>.2)&~pad
    expected=torch.ones((4,16,4),dtype=torch.float64);expected[:,:,0][selected]=4
    valid=(~pad).unsqueeze(-1)
    expected_grad=valid*expected/256
    assert torch.equal(direct.model.last_hat.grad,valid.expand_as(expected)/256)
    assert torch.equal(four.model.last_hat.grad,expected_grad)
    diff=four.model.last_hat.grad-direct.model.last_hat.grad
    support=torch.zeros_like(expected,dtype=torch.bool);support[:,:,0]=selected
    assert torch.equal(diff!=0,support)
    assert torch.equal(direct.model.mu.grad,four.model.mu.grad)
    assert torch.equal(direct.model.logvar.grad,four.model.logvar.grad)
    expected_extra=(3*torch.abs(batch['action']-direct.model.last_hat)[:,:,0]*selected).sum()/256
    assert torch.allclose(c[0]-a[0],expected_extra,rtol=0,atol=1e-15)
    assert torch.equal(expected[0,:6,0],torch.tensor([1,1,4,4,1,1],dtype=torch.float64))
    for p in (direct,one,four):
        assert p.model.calls==1 and p.model.latent_draws==1 and len(p.model._forward_hooks)==0
    # The real training recipe is FP32; repeat the forward/backward invariants.
    fp32=[];batch32={'action':batch['action'].float(),'action_is_pad':pad}
    for multiplier in (None,1.,4.):
        p=TinyPolicy(body).float();torch.manual_seed(886101)
        value=p(batch32) if multiplier is None else weighted_forward(p,batch32,raw,multiplier)
        value[0].backward();fp32.append((p,value,torch.get_rng_state().clone()))
    assert fp32[1][1][0] is fp32[1][0].original_return[0]
    assert all(p.model.last_hat.dtype==value[0].dtype==torch.float32 for p,value,_ in fp32)
    assert torch.equal(fp32[0][1][0],fp32[1][1][0])
    for x,y in zip(fp32[0][0].parameters(),fp32[1][0].parameters()):assert torch.equal(x.grad,y.grad)
    assert torch.equal(fp32[2][0].model.last_hat.grad,expected_grad.float())
    assert torch.equal(fp32[0][2],fp32[1][2]) and torch.equal(fp32[1][2],fp32[2][2])
    assert all(p.model.calls==p.model.latent_draws==1 and not p.model._forward_hooks for p,_,_ in fp32)
    exceptions=[]
    for mode in ('model','policy'):
        p=TinyPolicy(body)
        p.model.fail=mode=='model';p.fail_after=mode=='policy'
        # An unrelated preexisting hook must survive our temporary hook removal.
        handle=p.model.register_forward_hook(lambda *args:None)
        original_hooks=list(p.model._forward_hooks)
        try:weighted_forward(p,batch,raw,4.)
        except RuntimeError as e:assert str(e)=='INJECTED_'+mode.upper()+'_EXCEPTION'
        else:raise AssertionError('Injected exception did not propagate')
        assert list(p.model._forward_hooks)==original_hooks
        handle.remove();exceptions.append(mode+'_exception_removed_only_temporary_hook')
    result={'status':'PASS_REAL_CPU_TORCH_HOOK_BACKWARD_NOT_FULL_ACT',
            'torch':torch.__version__,'cuda':torch.version.cuda,'device':'cpu','dtypes':['float64','float32'],
            'saved_act_loss_source_sha256':hashlib.sha256(SAVED.read_bytes()).hexdigest(),
            'unmodified_saved_forward_ast_sha256':body_sha,
            'tested016_weighted_forward_sha256':hashlib.sha256((ROOT/'research/b1_objective_weight_20261028/objective.py').read_bytes()).hexdigest(),
            'weight1_same_original_loss_object':True,'weight1_loss_and_all_parameter_gradients_equal':True,
            'weight4_only_selected_dx_prediction_gradients_changed':True,
            'changed_prediction_coordinates':int(support.sum()),'kl_mu_logvar_gradients_unchanged_in_this_fixture':True,
            'model_forwards_per_case':1,'stochastic_draws_per_case':1,'rng_after_forward_equal_all3cases':True,
            'padding_and_strict_plus_minus_point2':'PASS','exception_hook_cleanup':exceptions,
            'defect_found_in016':False,'formal_optimizer_updates':0,'student_queries':0,
            'limits':'Tiny tensor generator and one diagnostic random draw; exact saved ACTPolicy.forward loss body. No ACT encoder, VAE reparameterization, images, CUDA, trained checkpoint or native environment was executed. Gradient support is prediction-space; shared ACT parameter gradients may change as intended.'}
    REPORT.mkdir(parents=True,exist_ok=True)
    path=REPORT/'TORCH_VERIFICATION.json'
    if path.exists():assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':print(json.dumps(verify(),indent=2))
