"""Fixed feedback SAC capability baseline; no model or environment constructed at import."""
import copy
import math
import numpy as np

INPUT_DIM = 280
ACTOR_PARAMETERS = 52996
CRITIC_PARAMETERS = 52865


def observation(token266, measured_joint5, base_xy, lane, step, arm, action_low, action_high):
    token = np.asarray(token266, dtype=np.float32)
    assert token.shape == (266,) and arm in ('fresh', 'held') and 0 <= lane < 6 and 0 <= step <= 1000
    joint = np.asarray(measured_joint5, dtype=np.float32) if arm == 'fresh' else token[133:138]
    base = np.asarray(base_xy, dtype=np.float32)
    width = np.asarray(action_high, dtype=np.float32) - np.asarray(action_low, dtype=np.float32)
    assert joint.shape == (5,) and base.shape == (2,) and np.all(width > 0)
    value = np.concatenate((token, joint, 2*(base-action_low)/width-1,
                            np.eye(6, dtype=np.float32)[lane], np.array([step/1000], np.float32)))
    assert value.shape == (INPUT_DIM,) and np.isfinite(value).all()
    return value


def physical_action(base_xy, applied_u):
    base = np.asarray(base_xy, np.float32); u = np.asarray(applied_u, np.float32)
    margin = np.minimum(np.float32(.01), np.float32(1)-np.abs(base))
    if base.shape != (2,) or u.shape != (2,) or not np.isfinite(base).all() or not np.isfinite(u).all():
        raise ValueError('Nonfinite or malformed action')
    if not np.all(margin > 0) or np.any(np.abs(u) > 1):
        raise ValueError('Native margin degenerate or residual outside tanh range; no clipping/division')
    action = base + margin*u
    if np.any(np.abs(action) > 1): raise ValueError('Physical mapping left native action Box')
    return action, margin


def update_due(controls):
    return controls >= 4096 and controls % 4 == 0


def reward_and_mask(success, step_after, interrupted=False):
    if interrupted: raise ValueError('STOP/interruption is not an artificial terminal transition')
    assert 1 <= step_after <= 1000
    terminal = bool(success or step_after == 1000)
    return float(bool(success)), float(not terminal), bool(success), bool(step_after == 1000)


def transition(obs, next_obs, base, applied_u, physical, reward, mask, terminated, truncated, query, next_query):
    expected, margin = physical_action(base, applied_u)
    assert np.array_equal(np.asarray(physical, np.float32), expected)
    x=np.asarray(obs,np.float32);nx=np.asarray(next_obs,np.float32)
    assert x.shape==nx.shape==(INPUT_DIM,) and np.isfinite(x).all() and np.isfinite(nx).all()
    assert mask == float(not (terminated or truncated)) and reward == float(terminated)
    if mask: assert next_query is not None
    return dict(obs=x.copy(), next_obs=nx.copy(), residual=np.asarray(applied_u,np.float32).copy(),
                physical=expected.copy(), base=np.asarray(base,np.float32).copy(), margin=margin.copy(),
                reward=reward, mask=mask, terminated=terminated, truncated=truncated,
                query=query, next_query=next_query)


def make_networks(device):
    import torch
    from torch import nn

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(280,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,4))
            with torch.no_grad():
                self.net[-1].weight.zero_();self.net[-1].bias.zero_();self.net[-1].bias[2:]=-2

        def sample(self,x,generator=None,deterministic=False):
            v=self.net(x);mu,logstd=v[:,:2],v[:,2:].clamp(-5,0)
            if deterministic:return mu.tanh(), None
            eps=torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=generator)
            pre=mu+logstd.exp()*eps;u=pre.tanh()
            # Stable tanh Jacobian. Density and fixed alpha are in normalized-u coordinates.
            logp=(-.5*eps.square()-logstd-.5*math.log(2*math.pi)
                  -2*(math.log(2)-pre-torch.nn.functional.softplus(-2*pre))).sum(-1,keepdim=True)
            return u, logp

    class Critic(nn.Module):
        def __init__(self):
            super().__init__();self.net=nn.Sequential(nn.Linear(282,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))
        def forward(self,x,u):return self.net(torch.cat((x,u),dim=-1))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(840201);actor=Actor()
        torch.manual_seed(840202);q1=Critic()
        torch.manual_seed(840203);q2=Critic()
    assert sum(p.numel() for p in actor.parameters())==ACTOR_PARAMETERS
    assert sum(p.numel() for p in q1.parameters())==CRITIC_PARAMETERS
    return tuple(v.to(device) for v in (actor,q1,q2))


class Learner:
    def __init__(self,device='cpu'):
        import torch
        self.torch=torch;self.device=device
        self.actor,self.q1,self.q2=make_networks(device)
        self.t1=copy.deepcopy(self.q1).requires_grad_(False);self.t2=copy.deepcopy(self.q2).requires_grad_(False)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.critic_optimizer=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4)
        self.noise=torch.Generator(device=device).manual_seed(840204)
        self.target_noise=torch.Generator(device=device).manual_seed(840205)
        self.replay_rng=np.random.default_rng(840206);self.schedule_rng=np.random.default_rng(840207)
        self.replay=[];self.controls=0;self.updates=0;self.actor_calls=0;self.critic_calls=0

    def act(self,x,deterministic=False):
        torch=self.torch
        with torch.inference_mode():
            self.actor_calls+=1
            u,_=self.actor.sample(torch.as_tensor(x,device=self.device).reshape(1,-1),self.noise,deterministic)
        proposed=u[0].cpu().numpy().copy()
        if deterministic:return proposed,proposed,True
        p=min(1.,self.controls/20000.)
        active=bool(self.schedule_rng.random()<p)
        return proposed,proposed if active else np.zeros(2,np.float32),active

    def append(self,row):
        if len(self.replay)>=128000: raise ValueError('Frozen replay/interaction cap reached')
        self.replay.append(row);self.controls+=1

    def batch(self):
        indices=self.replay_rng.integers(0,len(self.replay),256)
        return {k:self.torch.as_tensor(np.stack([self.replay[i][k] for i in indices]),device=self.device,dtype=self.torch.float32)
                for k in ('obs','next_obs','residual','reward','mask')}

    def update(self,batch):
        torch=self.torch;x,nx,u=batch['obs'],batch['next_obs'],batch['residual']
        r,m=batch['reward'].reshape(-1,1),batch['mask'].reshape(-1,1)
        with torch.no_grad():
            nu,logp=self.actor.sample(nx,self.target_noise)
            y=r+.999*m*(torch.minimum(self.t1(nx,nu),self.t2(nx,nu))-.0001*logp)
        self.actor_calls+=1;self.critic_calls+=2
        qloss=(self.q1(x,u)-y).square().mean()+(self.q2(x,u)-y).square().mean()
        self.critic_calls+=2
        self.critic_optimizer.zero_grad(set_to_none=True);qloss.backward()
        if not bool(torch.isfinite(qloss)) or not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for q in (self.q1,self.q2) for p in q.parameters()):
            raise FloatingPointError('Nonfinite critic loss/gradient; stop without resetting')
        self.critic_optimizer.step()
        for q in (self.q1,self.q2):q.requires_grad_(False)
        try:
            a,logp=self.actor.sample(x,self.noise)
            aloss=(.0001*logp-torch.minimum(self.q1(x,a),self.q2(x,a))).mean()
            self.actor_calls+=1;self.critic_calls+=2
            self.actor_optimizer.zero_grad(set_to_none=True);aloss.backward()
            if not bool(torch.isfinite(aloss)) or not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.actor.parameters()):
                raise FloatingPointError('Nonfinite actor loss/gradient; stop without resetting')
            self.actor_optimizer.step()
        finally:
            for q in (self.q1,self.q2):q.requires_grad_(True)
        with torch.no_grad():
            for target,current in ((self.t1,self.q1),(self.t2,self.q2)):
                for tp,cp in zip(target.parameters(),current.parameters()):tp.lerp_(cp,.005)
        for model in (self.actor,self.q1,self.q2,self.t1,self.t2):
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite updated state')
        self.updates+=1
        return dict(critic_loss=float(qloss.detach()),actor_loss=float(aloss.detach()))

    def snapshot(self):
        return copy.deepcopy(dict(models={k:getattr(self,k).state_dict() for k in ('actor','q1','q2','t1','t2')},
            actor_optimizer=self.actor_optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),
            noise=self.noise.get_state(),target_noise=self.target_noise.get_state(),
            replay_rng=self.replay_rng.bit_generator.state,schedule_rng=self.schedule_rng.bit_generator.state,
            replay=self.replay,controls=self.controls,updates=self.updates,actor_calls=self.actor_calls,critic_calls=self.critic_calls))

    def restore(self,payload):
        state=copy.deepcopy(payload)
        for k,v in state['models'].items():getattr(self,k).load_state_dict(v)
        self.actor_optimizer.load_state_dict(state['actor_optimizer']);self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.noise.set_state(state['noise']);self.target_noise.set_state(state['target_noise'])
        self.replay_rng.bit_generator.state=state['replay_rng'];self.schedule_rng.bit_generator.state=state['schedule_rng']
        self.replay=state['replay']
        for k in ('controls','updates','actor_calls','critic_calls'):setattr(self,k,state[k])
