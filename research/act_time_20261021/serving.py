"""Audited native ACT serving. No optimizer, teacher or future observation inputs."""
from collections import deque
import copy
import hashlib
import math
import time

ARMS = {'ACT_H6': (6, None), 'ACT_H1': (1, None), 'ACT_TE': (1, .01)}
OBS_KEYS = ('observation.images.cam_top', 'observation.images.cam_side', 'observation.state')


def observation_hash(batch):
    h = hashlib.sha256()
    for key in OBS_KEYS:
        value = batch[key].detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str(value.shape).encode())
        h.update(str(value.dtype).encode()); h.update(value.tobytes())
    return h.hexdigest()


class Serving:
    """One episode, batch=1; P_s[j] executes at s+j in normalized action space.

    Native select_action owns queues and TE arithmetic. This class independently
    records contributions, reconstructs its output and guards the episode tail.
    episode_steps is an external execution budget, never an expert prediction.
    """
    def __init__(self, policy, arm, identity, action_stats, ensemble_class=None, event_sink=None):
        if arm not in ARMS: raise ValueError('Unregistered serving arm')
        if policy.config.chunk_size != 16: raise ValueError('H16 required')
        self.policy, self.arm, self.identity = policy, arm, copy.deepcopy(identity)
        self.event_sink = event_sink or (lambda kind,value: None)
        self.stats = copy.deepcopy(action_stats)
        if (len(self.stats['mean']) != 2 or len(self.stats['std']) != 2
                or not all(math.isfinite(x) for x in self.stats['mean'] + self.stats['std'])
                or min(self.stats['std']) <= 0): raise ValueError('Fixed action2 statistics required')
        steps, coeff = ARMS[arm]
        policy.config.n_action_steps = steps; policy.config.temporal_ensemble_coeff = coeff
        if coeff is None:
            if hasattr(policy, 'temporal_ensembler'): del policy.temporal_ensembler
            policy._action_queue = deque([], maxlen=steps)
        else:
            if ensemble_class is None:
                from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
                ensemble_class = ACTTemporalEnsembler
            policy.temporal_ensembler = ensemble_class(coeff, 16)
        self.original_predict = policy.predict_action_chunk
        policy.predict_action_chunk = self._predict
        self.reset('unstarted', 0)

    def reset(self, episode_id, episode_steps):
        if type(episode_steps) is not int or episode_steps < 0: raise ValueError('Execution budget required')
        self.episode_id, self.length, self.t = episode_id, episode_steps, 0
        self.chunks, self.predictions, self.trace, self.query_count = [], [], [], 0
        self.policy.reset()

    def _predict(self, batch):
        self.event_sink('query_entered',dict(arm=self.arm,t=self.t))
        started = time.perf_counter(); values = self.original_predict(batch)
        import torch
        if tuple(values.shape) != (1, 16, 2) or not torch.isfinite(values).all():
            raise ValueError('Actual ACT chunk is not finite [1,16,2]')
        self.query_count += 1
        self.chunks.append(dict(s=self.t, chunk=values.detach().cpu().tolist()[0],
            valid=[self.t+j < self.length for j in range(16)],
            observation_sha256=observation_hash(batch), inference_s=time.perf_counter()-started))
        self.predictions.append(copy.deepcopy(self.chunks[-1]))
        self.event_sink('query_returned',dict(arm=self.arm,**self.chunks[-1]))
        return values

    def close(self):
        self.policy.predict_action_chunk = self.original_predict

    def step(self, observation):
        import torch
        if self.t >= self.length: raise StopIteration('Episode budget exhausted; tail cannot execute')
        if set(observation) != set(OBS_KEYS): raise ValueError('Only legal deployment observations accepted')
        for key, shape in zip(OBS_KEYS, ((1,3,224,224),(1,3,224,224),(1,5))):
            if tuple(observation[key].shape) != shape or not torch.isfinite(observation[key]).all():
                raise ValueError('Invalid observation '+key)
        with torch.inference_mode(): actual = self.policy.select_action(observation)
        output = actual.detach().cpu().tolist()[0]
        active = [c for c in self.chunks if 0 <= self.t-c['s'] < 16 and c['valid'][self.t-c['s']]]
        if self.arm != 'ACT_TE': active = active[-1:]
        raw = [math.exp(-.01*i) if self.arm == 'ACT_TE' else 1. for i in range(len(active))]
        total = sum(raw)
        contributions = [dict(s=c['s'], j=self.t-c['s'], weight=w/total,
            prediction=c['chunk'][self.t-c['s']]) for c,w in zip(active,raw)]
        rebuilt = [sum(v['weight']*v['prediction'][d] for v in contributions) for d in range(2)]
        if not contributions or not all(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-6) for a,b in zip(output,rebuilt)):
            raise ValueError('Native output differs from absolute-time reconstruction')
        row = dict(episode=self.episode_id,t=self.t,arm=self.arm,query_count=self.query_count,
            observation_sha256=observation_hash(observation),contributions=contributions,
            normalized_action=output,reconstructed=rebuilt,
            action_xy_m=[output[d]*self.stats['std'][d]+self.stats['mean'][d] for d in range(2)])
        self.trace.append(row); self.t += 1
        self.event_sink('served_action',row)
        # At time t no older-than-H16 chunk can contribute again.
        self.chunks = [c for c in self.chunks if self.t-c['s'] < 16]
        return row

    def state(self):
        native = {}
        if self.arm == 'ACT_TE':
            e = self.policy.temporal_ensembler
            native = {k: None if getattr(e,k) is None else getattr(e,k).detach().cpu().clone()
                for k in ('ensembled_actions','ensembled_actions_count')}
        else: native['queue'] = [x.detach().cpu().clone() for x in self.policy._action_queue]
        return dict(format=1,identity=self.identity,arm=self.arm,stats=self.stats,episode=self.episode_id,
            length=self.length,t=self.t,chunks=copy.deepcopy(self.chunks),query_count=self.query_count,native=native)

    def restore(self, state, device):
        if (state['format'] != 1 or state['identity'] != self.identity or state['arm'] != self.arm
                or state['stats'] != self.stats): raise ValueError('Serving checkpoint identity differs')
        self.reset(state['episode'],state['length']); self.t=state['t']
        if not 0 <= self.t <= self.length: raise ValueError('Invalid serving cursor')
        self.chunks=copy.deepcopy(state['chunks']); self.query_count=state['query_count']
        if self.arm == 'ACT_TE':
            for key,value in state['native'].items():
                setattr(self.policy.temporal_ensembler,key,None if value is None else value.to(device))
        else:
            self.policy._action_queue.extend(x.to(device) for x in state['native']['queue'])
