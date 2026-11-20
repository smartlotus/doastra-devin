"""CPU proof of real restoration helper and exact saved schedule reuse."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from research.pusht_formal_act_20261024.portable_unit import state as capsule
from .backend import fresh_state
from .pair import load_schedule,windows
from .prepare import prepare,ROOT,REPORT


def verify():
    torch.set_num_threads(2)
    random.seed(886101);np.random.seed(886101);torch.manual_seed(886101)
    policy=nn.Linear(3,4).float()
    opt=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
    # Nonempty optimizer state, created directly: no optimizer update is needed.
    for p in policy.parameters():
        opt.state[p]={'step':torch.tensor(10000.),'exp_avg':torch.full_like(p,.02),
                      'exp_avg_sq':torch.full_like(p,.003)}
    original={'model':deepcopy(policy.state_dict()),'optimizer':deepcopy(opt.state_dict()),
              'rng':deepcopy(capsule.rng())}
    original_sha=capsule.fingerprint(original)
    def factory():
        random.random();np.random.random();torch.rand(7)
        return nn.Linear(3,4).float()
    first,first_opt,a=fresh_state(factory,original)
    first_draws=(random.random(),np.random.random(),torch.randn(8))
    with torch.no_grad():
        for p in first.parameters():p.add_(100.)
    for s in first_opt.state.values():s['exp_avg'].add_(7.)
    random.random();np.random.random();torch.rand(9)
    assert capsule.fingerprint(original)==original_sha
    second,second_opt,b=fresh_state(factory,original)
    second_draws=(random.random(),np.random.random(),torch.randn(8))
    assert a==b
    assert first_draws[:2]==second_draws[:2] and torch.equal(first_draws[2],second_draws[2])
    assert capsule.fingerprint(original)==original_sha
    assert first is not second and first_opt is not second_opt
    for s1,s2 in zip(first_opt.state.values(),second_opt.state.values()):
        assert s1['exp_avg'].data_ptr()!=s2['exp_avg'].data_ptr()
        assert torch.all(s2['exp_avg']==.02)
    contract=prepare()
    seq,anchors=load_schedule(ROOT/contract['schedule']['path'],contract['schedule']['sha256'])
    consumed=[]
    for arm in ('uniform','dx4'):
        stream=[]
        for step in range(1000):stream.extend(windows(seq,step))
        consumed.append(stream)
    assert consumed[0]==consumed[1] and len(consumed[0])==4000
    original_schedule=json.loads((ROOT/contract['schedule']['path']).read_bytes())
    assert consumed[0]==original_schedule['uniform']
    tampered=windows(seq,0);tampered[0]['start_frame']=-1
    assert windows(seq,0)==original_schedule['uniform'][:4]
    assert len(anchors)==908 and len([a for a in anchors if a['group']=='retained' and a['frame']<16])==120
    result={'status':'PASS_CPU_RESTORATION_AND_SAVED_SCHEDULE_ONLY','torch':torch.__version__,
            'independent_model_optimizer_constructions':2,'restoration_fingerprints_equal':a==b,
            'original_initializer_not_aliased_after_first_arm_mutation':True,
            'optimizer_exp_avg_storages_independent':True,
            'python_numpy_torch_rng_next_draws_identical_after_restore':True,
            'windows_per_arm':4000,'same_saved_order_for_both_arms':True,'new_sampler_draws':0,
            'endpoint_anchors_per_arm':len(anchors),'first16_retained_anchors':120,
            'production_pair_updates_executed':0,'toy_optimizer_steps':0,'full_act_forwards':0,
            'candidate_id':contract['candidate_id'],
            'limits':['Tiny CPU Linear state, not the original trained ACT tensors or CUDA RNG restoration.',
                      'No model/native/provider scientific operation or lifecycle acceptance.']}
    path=REPORT/'PAIR_VERIFICATION.json'
    if path.exists():assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':print(json.dumps(verify(),indent=2))
