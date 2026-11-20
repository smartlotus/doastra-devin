"""Two fresh restorations on one admitted runtime; no old-control reuse."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from research.b1_exposure_screen_20261025.backend import Backend as OriginalBackend,restore_pair_state
from research.pusht_formal_act_20261024.portable_unit import state as capsule
from research.b1_objective_weight_20261028.objective import weighted_forward

ARMS=('uniform','dx4')


def fresh_state(policy_factory, original):
    """Used by production and CPU isolation checks; no optimizer step here."""
    import torch
    policy=policy_factory()
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
    identity=restore_pair_state(policy,optimizer,original)
    return policy,optimizer,identity


class Backend(OriginalBackend):
    def __init__(self,*args,contract,**kwargs):
        self.pair_contract=contract
        root=Path(__file__).resolve().parents[2]
        for name,expected in contract['source_binding'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Frozen candidate source differs: '+name)
        super().__init__(*args,**kwargs)
        expected=contract['runtime_requirements']
        if ('.'.join(self.runtime['python'].split('.')[:2])!=expected['python_major_minor'] or
            not self.runtime['platform'].startswith(expected['platform']+'-') or
            self.runtime['device']!=expected['device'] or self.runtime['cuda']!=expected['cuda']):
            raise ValueError('New pair runtime requirements differ')
        self.pair_initial=None
        self.initial_runtime=dict(self.runtime)

    def restore_initial(self,arm):
        if arm not in ARMS or arm in self.restored:
            raise ValueError('Only one construction per new pair arm')
        from research.kaggle_adapter_20261024.b1_execution import qualify_runtime
        if qualify_runtime()!=self.initial_runtime:
            raise ValueError('Runtime changed inside paired execution')
        self.close();self.restored.add(arm);self.arm=arm;self.step=0
        self.model_module.seed_all(886101)
        factory=lambda:self.model_module.model(SimpleNamespace(**self.recipe,device='cuda'),128).float()
        self.policy,self.optimizer,identity=fresh_state(factory,self.original)
        if self.pair_initial is None:self.pair_initial=identity
        elif identity!=self.pair_initial:raise ValueError('Pair model/optimizer/RNG initializer differs')
        return {'restored':identity,'runtime':self.runtime,'multiplier':1 if arm=='uniform' else 4}

    def update(self,windows):
        import torch
        if len(windows)!=4 or self.step>=1000 or self.arm not in ARMS:
            raise ValueError('Fixed pair arm scope exceeded')
        indices=[(self.indices[w['episode_id']],w['start_frame']) for w in windows]
        batch=self.dataset.batch(indices,'cuda')
        raw=np.stack([self.dataset.arrays[i]['action'][np.minimum(t+np.arange(16),len(self.dataset.arrays[i]['action'])-1)]
                      for i,t in indices])
        self.policy.train();self.optimizer.zero_grad(set_to_none=True)
        loss,_=weighted_forward(self.policy,batch,torch.as_tensor(raw,device='cuda'),
                                1. if self.arm=='uniform' else 4.)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss before update')
        loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.parameters(),10.,error_if_nonfinite=True)
        self.optimizer.step();self.step+=1
        return float(loss.detach())

    def save(self,path):
        if self.policy is None or self.optimizer is None:raise ValueError('No active pair state')
        capsule.save(path,{'schema':'b1.objective-pair.state.v1','arm':self.arm,'step':self.step,
            'model':self.policy.state_dict(),'optimizer':self.optimizer.state_dict(),'rng':capsule.rng(),
            'schedule_sha256':self.pair_contract['schedule']['sha256'],
            'original_checkpoint_sha256':self.pair_contract['initializer']['member_sha256'],
            'recipe':self.recipe,'stats':self.original['stats'],'runtime':self.runtime,
            'multiplier':1 if self.arm=='uniform' else 4,'resume_authorized':False})
